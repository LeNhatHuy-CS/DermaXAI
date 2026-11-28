"""Train GA-ECBM on Derm7pt with EfficientNet-B0 inside the xmed-lab ECBM recipe (validation only).

GA-ECBM is added to the recipe of experiments/run_ecbm_efficientnet_b0_paper.py the way the paper adds it to the official
ECBM code on CUB (GA-ECBM repo, cub/ga_ecbm.py + cub/ga_litmodel.py):
- kept from ECBM: EfficientNet-B0, E_class and E_concept of src/ecbm.py (hidden 512, dropout 0.2), author CUB transforms
  (299) and class-balanced sampler, SGD 0.01 / 0.9 / 4e-5 on every parameter (the gate at the common learning rate),
  batch 64, ReduceLROnPlateau on the train loss, 100 epochs, last checkpoint, the official 3:1:1 loss with cy_augment
  (L_xc and L_cy on the perturbed concepts, as in the author code) and the 1:1:1 validation loss (logged only);
- GA-ECBM: E_global(c, y) = -(b_y + sum_g theta_g(y, c_g)) instead of the MLP, the gate w(k) (a_i = -1.5 as on Derm7pt
  in the paper, w(7) ~ 0.24), and the marginal, intervention (half of the cases without the image branch) and
  monotonicity losses with unit weights on the clean concepts;
- inference: exact closed-form posterior; intervention: verified groups fixed to the true state, image branch x w(k),
  unverified groups re-estimated from the posterior. All 128 subsets of the seven groups are scored.
The test split is never loaded.
"""

import argparse
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # derm7pt_binary/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import runtime
from src.dataset import CONCEPT_NAMES, CONCEPT_NUM_CLASSES, compute_train_observed_states
from src.protocol import load_concept_schema, manifest_fingerprint, validate_concept_schema

import numpy as np
import torch
import torch.nn.functional as F

from experiments.run_ecbm_efficientnet_b0_paper import MANIFEST, make_loaders
from experiments.run_ecbm_original import (AUTHOR_CODE, DEFAULT_BATCH_SIZE, DEFAULT_IMAGE_SIZE, DROPOUT, HIDDEN_DIM,
                                           LEARNING_RATE, MOMENTUM, PERTURBATION, TRAIN_WEIGHTS, WEIGHT_DECAY)
from src.ecbm import perturb_concepts
from src.ga_ecbm import GATE_INIT, GatedAdditiveECBM
from src.metrics import compute_concept_metrics, compute_metrics
from src.selection import DEFAULT_THRESHOLD_METRIC, select_threshold

BACKBONE = "efficientnet_b0"
DEFAULT_EPOCHS = 100
OUTPUT_ROOT = PROJECT_ROOT / "results" / "ga_ecbm_efficientnet_b0_paper"
GA_CODE = {"paper": "GA-ECBM (Le, Tran-Duong)", "repo": "https://github.com/LeNhatHuy219/GA-ECBM",
           "modules": "cub/ga_ecbm.py, cub/ga_litmodel.py; Derm7pt gate init from derm7pt notebook section 6"}


def build_model(pretrained, gate_init=GATE_INIT):
    return GatedAdditiveECBM(CONCEPT_NAMES, CONCEPT_NUM_CLASSES, num_classes=2, pretrained=pretrained,
                             hidden_dim=HIDDEN_DIM, dropout=DROPOUT, backbone=BACKBONE, gate_init=gate_init)


def draw_interventions(batch, groups):
    # ga_losses: each case verifies each group with probability r ~ U(0, 1); d ~ Bernoulli(0.5) switches the image branch
    # off; one more unverified group is added for the monotonicity term. Drawn once per batch of 64 (on the CPU) so that
    # gradient accumulation sees the same draws as a full batch.
    mask = torch.rand(batch, groups) < torch.rand(batch, 1)
    drop = torch.rand(batch) < 0.5
    extra = torch.multinomial((~mask).float() + 1e-9, 1).squeeze(1)
    mask_more = mask.clone()
    mask_more[torch.arange(batch), extra] = True
    return {"mask": mask, "drop": drop, "mask_more": mask_more}


def ga_loss(model, images, perturbed, clean, labels, draws, weights=TRAIN_WEIGHTS):
    """ga_losses of the paper's CUB code for categorical groups; returns (total, components, (log_p_y, p_concepts)).

    The official terms reuse one forward pass: L_xc and L_cy on the perturbed concepts (author_loss of the ECBM runner),
    L_xy on E_class. The added terms use the same energies and the clean concepts.
    """
    features = model.extract_features(images)
    e_class, e_concepts = model.class_energies(features), model.concept_energies(features)
    loss_xy = F.cross_entropy(-e_class, labels)
    loss_xc = sum(F.cross_entropy(-energy, perturbed[:, g]) for g, energy in enumerate(e_concepts))
    loss_cy = F.cross_entropy(-model.global_class_energies(perturbed), labels)
    w_xy, w_xc, w_cy = weights
    base = w_xy * loss_xy + w_xc * loss_xc + w_cy * loss_cy

    log_p_y, p_concepts = model.posterior_from_energies(e_class, e_concepts)
    joint = F.nll_loss(log_p_y, labels) + sum(F.nll_loss(torch.log(p.clamp_min(1e-8)), clean[:, g])
                                              for g, p in enumerate(p_concepts)) / len(p_concepts)
    mask, drop, mask_more = (draws[key].to(labels.device) for key in ("mask", "drop", "mask_more"))
    zero = torch.zeros(len(labels), dtype=e_class.dtype, device=labels.device)
    w_k = torch.where(drop, zero, model.gate(mask.sum(1)))
    log_int, _ = model.posterior_from_energies(e_class, e_concepts, mask, clean, w_k)
    loss_int = F.nll_loss(log_int, labels, reduction="none")
    w_more = torch.where(drop, zero, model.gate(mask_more.sum(1)))
    log_more, _ = model.posterior_from_energies(e_class, e_concepts, mask_more, clean, w_more)
    mono = F.relu(F.nll_loss(log_more, labels, reduction="none") - loss_int).mean()
    total = base + joint + loss_int.mean() + mono
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite GA-ECBM training loss")
    parts = {"class": loss_xy, "concept": loss_xc, "global": loss_cy, "joint": joint, "int": loss_int.mean(),
             "mono": mono, "val_like": loss_xy + loss_xc + loss_cy}
    return total, {name: float(value.detach()) for name, value in parts.items()}, (log_p_y, p_concepts)


def train_one_epoch(model, loader, optimizer, device, accumulate=1, max_batches=None):
    # One SGD step per batch of 64; perturbation and intervention draws are made on the whole batch, then split.
    model.train()
    totals, correct, seen = {}, 0, 0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        images, labels = batch["image"].to(device), batch["label"].to(device)
        clean = batch["concept_indices"].to(device)
        perturbed = perturb_concepts(clean, model.state_counts, *PERTURBATION)
        draws = draw_interventions(len(labels), len(model.state_counts))
        optimizer.zero_grad(set_to_none=True)
        size = -(-len(labels) // accumulate)
        for start in range(0, len(labels), size):
            part = slice(start, start + size)
            loss, parts, (log_p_y, _) = ga_loss(model, images[part], perturbed[part], clean[part], labels[part],
                                                {key: value[part] for key, value in draws.items()})
            (loss * len(labels[part]) / len(labels)).backward()
            correct += int((log_p_y.argmax(1) == labels[part]).sum())
            for name, value in {"total": float(loss.detach()), **parts}.items():
                totals[name] = totals.get(name, 0.0) + value * len(labels[part])
        optimizer.step()
        seen += len(labels)
    return {**{name: value / seen for name, value in totals.items()}, "posterior_accuracy": correct / seen}


@torch.no_grad()
def validation_loss(model, loader, device):
    # GALitModel.validation_step: L_xy + L_xc + L_cy (1:1:1) on perturbed concepts, eval mode; logged only.
    model.eval()
    total, seen = 0.0, 0
    for batch in loader:
        labels, clean = batch["label"].to(device), batch["concept_indices"].to(device)
        perturbed = perturb_concepts(clean, model.state_counts, *PERTURBATION)
        _, parts, _ = ga_loss(model, batch["image"].to(device), perturbed, clean, labels,
                              draws=draw_interventions(len(labels), len(model.state_counts)))
        total += parts["val_like"] * len(labels)
        seen += len(labels)
    return total / seen


@torch.no_grad()
def energies(model, loader, device):
    model.eval()
    e_class, e_concepts, labels, concepts = [], [], [], []
    for batch in loader:
        features = model.extract_features(batch["image"].to(device))
        e_class.append(model.class_energies(features).cpu())
        e_concepts.append([energy.cpu() for energy in model.concept_energies(features)])
        labels.append(batch["label"])
        concepts.append(batch["concept_indices"])
    return (torch.cat(e_class), [torch.cat(parts) for parts in zip(*e_concepts)], torch.cat(labels).numpy(),
            torch.cat(concepts))


def _concept_metrics(concepts_np, concept_pred, train_observed_states):
    return compute_concept_metrics({c: concepts_np[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                                   {c: concept_pred[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                                   CONCEPT_NUM_CLASSES, train_observed_states=train_observed_states)


@torch.no_grad()
def evaluate(model, valid_loader, valid_df, train_observed_states, device, threshold_metric=DEFAULT_THRESHOLD_METRIC):
    e_class, e_concepts, labels, concepts_true = energies(model, valid_loader, device)
    model.cpu().eval()
    log_p_y, p_concepts = model.posterior_from_energies(e_class, e_concepts)
    probabilities = log_p_y.exp().double().numpy()
    scores = probabilities[:, 1]
    threshold, _ = select_threshold(labels, scores, threshold_metric)
    concepts_np = concepts_true.numpy()
    concept_pred = np.stack([p.argmax(1).numpy() for p in p_concepts], 1)
    direct_pred = np.stack([energy.argmin(1).numpy() for energy in e_concepts], 1)
    base_argmax = probabilities.argmax(1) == labels
    base_threshold = (scores >= threshold).astype(int) == labels

    groups = len(CONCEPT_NAMES)
    gate = model.gate(torch.arange(groups + 1))
    curve, rows = [], []
    for size in range(groups + 1):
        level = {key: [] for key in ("f1_macro_argmax", "f1_macro_threshold", "roc_auc", "help_argmax", "harm_argmax",
                                     "help_threshold", "harm_threshold", "unverified_concept_accuracy")}
        for subset in combinations(range(groups), size):
            mask = torch.zeros(len(labels), groups, dtype=torch.bool)
            mask[:, list(subset)] = True
            log_p, p_c = model.posterior_from_energies(e_class, e_concepts, mask, concepts_true,
                                                       gate[size].expand(len(labels)))
            result = log_p.exp().double().numpy()
            at_argmax = compute_metrics(labels, result.argmax(1), result[:, 1])
            at_threshold = compute_metrics(labels, (result[:, 1] >= threshold).astype(int), result[:, 1])
            right_argmax = result.argmax(1) == labels
            right_threshold = (result[:, 1] >= threshold).astype(int) == labels
            unverified = [g for g in range(groups) if g not in subset]
            row = {"groups": [CONCEPT_NAMES[g] for g in subset], "m": size,
                   "f1_macro_argmax": at_argmax["f1_macro"], "f1_macro_threshold": at_threshold["f1_macro"],
                   "roc_auc": at_argmax["roc_auc"],
                   "help_argmax": float((~base_argmax & right_argmax).mean()),
                   "harm_argmax": float((base_argmax & ~right_argmax).mean()),
                   "help_threshold": float((~base_threshold & right_threshold).mean()),
                   "harm_threshold": float((base_threshold & ~right_threshold).mean()),
                   "unverified_concept_accuracy": (float(np.mean([(p_c[g].argmax(1).numpy() == concepts_np[:, g]).mean()
                                                                  for g in unverified])) if unverified else None)}
            rows.append(row)
            for key in level:
                if row[key] is not None:
                    level[key].append(row[key])
        curve.append({"m": size, "num_subsets": len(level["roc_auc"]),
                      **{key: (float(np.mean(values)) if values else None) for key, values in level.items()}})
    early = curve[1:4]
    concepts_record = {"true": {c: concepts_np[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                       "pred": {c: concept_pred[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                       "probabilities": {c: p_concepts[i].numpy() for i, c in enumerate(CONCEPT_NAMES)}}
    return {
        "inference": "exact closed-form posterior (additive E_global), weights (w(k), 1, 1)",
        "decision_threshold": float(threshold),
        "validation_metrics_official_argmax": compute_metrics(labels, probabilities.argmax(1), scores),
        "validation_metrics": compute_metrics(labels, (scores >= threshold).astype(int), scores),
        "validation_concept_metrics": _concept_metrics(concepts_np, concept_pred, train_observed_states),
        "validation_concept_metrics_direct_energy": _concept_metrics(concepts_np, direct_pred, train_observed_states),
        "concept_readout": "argmax of the posterior p(c_g | x); *_direct_energy: argmin of E_concept",
        "gate": {"w": gate.tolist(), "a": model.gate_steps.detach().tolist()},
        "theta": {c: model.theta[i].detach().tolist() for i, c in enumerate(CONCEPT_NAMES)},
        "label_bias": model.label_bias.detach().tolist(),
        "intervention": {
            "procedure": "verified groups fixed to the true state, image branch x w(k), unverified groups summed out "
                         "(exact posterior); all subsets of each size averaged; k = 0 is the unintervened model",
            "threshold_policy": "fixed at the unintervened validation threshold",
            "help_harm": "share of all validation cases turned wrong->correct / correct->wrong relative to k = 0",
            "curve": curve,
            "roc_auc_k1_3": float(np.mean([e["roc_auc"] for e in early])),
            "f1_macro_k1_3_argmax": float(np.mean([e["f1_macro_argmax"] for e in early])),
            "f1_macro_k1_3_threshold": float(np.mean([e["f1_macro_threshold"] for e in early])),
            "harm_k1_3_argmax": float(np.mean([e["harm_argmax"] for e in early])),
            "help_k1_3_argmax": float(np.mean([e["help_argmax"] for e in early])),
            "f1_macro_k7_argmax": curve[-1]["f1_macro_argmax"],
            "f1_macro_k7_threshold": curve[-1]["f1_macro_threshold"],
            "subsets": rows,
        },
        "validation_predictions": runtime.sample_prediction_records(valid_df, (scores >= threshold).astype(int),
                                                                    scores, concepts_record),
    }


def run(seed, epochs, device_name, num_workers, output_root, accumulate=1, evaluate_only=False, max_train_batches=None):
    if epochs < 1 or (max_train_batches is not None and max_train_batches < 1):
        raise ValueError("Epoch and batch limits must be positive")
    if accumulate < 1 or DEFAULT_BATCH_SIZE % accumulate:
        raise ValueError(f"accumulate must divide the batch size {DEFAULT_BATCH_SIZE}")
    run_dir = Path(output_root) / (f"seed{seed}_e{epochs}" + (f"_acc{accumulate}" if accumulate > 1 else ""))
    checkpoint_path = run_dir / "last.pth"
    results_path = run_dir / "validation.json"
    if results_path.exists():
        raise FileExistsError(f"Results already exist: {results_path}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    runtime.set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = runtime.get_device(device_name)
    schema = load_concept_schema(MANIFEST)
    if schema["total_states"] != 28:
        raise ValueError("Expected the original Derm7pt schema with 28 concept states")
    fingerprint = manifest_fingerprint(MANIFEST)
    train_loader, valid_loader = make_loaders(num_workers)
    train = train_loader.dataset
    observed_states = compute_train_observed_states(train.df, train.label_mapping)
    config = {
        "model": "ga_ecbm_efficientnet_b0_paper", "author_code": AUTHOR_CODE, "ga_code": GA_CODE,
        "backbone": BACKBONE, "pretrained_weights": "ImageNet DEFAULT", "backbone_trainable": True,
        "seed": seed, "epochs": epochs, "batch_size": DEFAULT_BATCH_SIZE, "image_size": DEFAULT_IMAGE_SIZE,
        "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT,
        "optimizer": "SGD (all parameters, gate at the common learning rate)", "learning_rate": LEARNING_RATE,
        "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY, "scheduler": "ReduceLROnPlateau on train loss",
        "train_weights": TRAIN_WEIGHTS, "concept_perturbation": PERTURBATION, "class_or_concept_loss_weights": False,
        "official_loss_targets": "perturbed concepts for L_xc and L_cy (author cy_augment modifies the batch in place)",
        "added_losses": "marginal + intervention (r ~ U(0,1) per case, image branch off for half) + monotonicity, "
                        "unit weights, clean concepts",
        "gate_init": GATE_INIT, "validation_loss": "L_xy + L_xc + L_cy on perturbed concepts, eval mode, logged only",
        "train_sampler": "inverse class-frequency sampling with replacement", "train_drop_last": True,
        "transforms": "author CUB transforms", "final_checkpoint": "last", "concept_states": 28,
        "adaptations": ["EfficientNet-B0 backbone", "Derm7pt split and binary diagnosis",
                        "seven categorical concept groups (theta_g(y, s) for every state)",
                        "perturbation moves a selected group to a different random state (author: binary flip)"]
                       + ([f"gradient accumulation {accumulate} x {DEFAULT_BATCH_SIZE // accumulate} "
                           "(same batches, draws and gradient; BatchNorm over micro-batches)"] if accumulate > 1 else []),
        "gradient_accumulation": accumulate, "device": str(device), "deterministic_algorithms": "warn_only",
        "max_train_batches": max_train_batches,
    }

    if evaluate_only:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        validate_concept_schema(checkpoint, MANIFEST)
        if (checkpoint["epoch"] != epochs or checkpoint["config"]["seed"] != seed
                or checkpoint["manifest_fingerprint"] != fingerprint):
            raise ValueError("Checkpoint does not match the completed run and current manifest")
        model = build_model(pretrained=False, gate_init=checkpoint["config"]["gate_init"])
        model.load_state_dict(checkpoint["model_state_dict"])
        config, history = checkpoint["config"], checkpoint["history"]
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        model = build_model(pretrained=True).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=10)
        history = []
        print(f"Derm7pt GA-ECBM | {BACKBONE} | 28 states | hidden {HIDDEN_DIM} | batch {DEFAULT_BATCH_SIZE} "
              f"| gate init {GATE_INIT} | {device} | output {run_dir}", flush=True)
        for epoch in range(1, epochs + 1):
            started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            losses = train_one_epoch(model, train_loader, optimizer, device, accumulate, max_batches=max_train_batches)
            scheduler.step(losses["total"])
            val_loss = validation_loss(model, valid_loader, device)
            gate = model.gate(torch.tensor([7], device=device))
            history.append({"epoch": epoch, "lr": lr, "train_loss": losses, "validation_loss": val_loss,
                            "gate_w7": float(gate[0]), "seconds": time.monotonic() - started})
            temp = checkpoint_path.with_suffix(".tmp")
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "config": config,
                        "history": history, "concept_schema": schema, "manifest_fingerprint": fingerprint}, temp)
            temp.replace(checkpoint_path)
            print(f"Epoch {epoch}/{epochs} | lr {lr:.0e} | train loss {losses['total']:.4f} "
                  f"(class {losses['class']:.3f}, concept {losses['concept']:.3f}, global {losses['global']:.3f}, "
                  f"joint {losses['joint']:.3f}, int {losses['int']:.3f}, mono {losses['mono']:.4f}) "
                  f"| post acc {losses['posterior_accuracy']:.3f} | w(7) {history[-1]['gate_w7']:.3f} "
                  f"| val loss {val_loss:.4f} | {history[-1]['seconds']:.0f}s", flush=True)

    if device.type == "mps":
        torch.mps.empty_cache()
    print("Evaluating validation and all 128 concept subsets", flush=True)
    evaluation = evaluate(model.to(device), valid_loader, valid_loader.dataset.df, observed_states, device)
    result = {"model": config["model"], "hyperparameters": config, "history": history,
              "concept_schema": schema, "manifest_fingerprint": fingerprint,
              "checkpoint_path": str(checkpoint_path.resolve()), "checkpoint_sha256": runtime.file_sha256(checkpoint_path),
              "test_evaluated": False, **evaluation}
    with TemporaryDirectory(dir=run_dir) as staging:
        staged_results = Path(staging) / results_path.name
        runtime.save_json(staged_results, result)
        os.link(staged_results, results_path)
    print(f"Validation saved to {results_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--device", dest="device_name", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--accumulate", type=int, default=1,
                        help="Split each batch of 64 into N forward/backward passes when GPU memory is short (e.g. 4)")
    parser.add_argument("--evaluate_only", action="store_true", help="Evaluate an existing final checkpoint")
    parser.add_argument("--max_train_batches", type=int, help=argparse.SUPPRESS)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
