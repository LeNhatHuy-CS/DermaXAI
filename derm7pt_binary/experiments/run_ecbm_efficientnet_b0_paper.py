"""Run the published CUB ECBM recipe on Derm7pt with EfficientNet-B0 and raw concepts.

Follows xmed-lab/ECBM (commit d38c43a): the energy networks of src/ecbm.py (numerically matched to EBM_GL), hidden 512,
dropout 0.2; author CUB transforms (299) and class-balanced sampler; SGD 0.01 / momentum 0.9 / wd 4e-5, batch 64,
ReduceLROnPlateau on the train loss, 300 epochs, last checkpoint; loss 3:1:1 without class or concept weights;
gradient inference 1:1:0.01 and the two-round intervention with weights 0:0:3.
As in the author code, cy_augment perturbs the batch concept tensor in place before the concept loss is computed, so
both L_xc and L_cy use the perturbed concepts, and the logged validation loss (1:1:1) is also computed on perturbed
concepts. Validation only; the test split is never loaded.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # derm7pt_binary/
REPO_ROOT = PROJECT_ROOT.parent                              # gốc repo, chứa Derm7pt/ (ảnh)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import runtime
from src.dataset import Derm7ptDataset, compute_train_observed_states
from src.protocol import load_concept_schema, manifest_fingerprint, validate_concept_schema

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from experiments.run_ecbm_original import (
    AUTHOR_CODE, DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_IMAGE_SIZE, DROPOUT,
    HIDDEN_DIM, INFERENCE_BATCH, INFERENCE_SETTINGS, INFERENCE_WEIGHTS, INTERVENTION_WEIGHTS,
    LEARNING_RATE, MAX_INFERENCE_STEPS, MOMENTUM, PERTURBATION, TRAIN_WEIGHTS, WEIGHT_DECAY,
    build_model, evaluate,
)
from src.ecbm import perturb_concepts

BACKBONE = "efficientnet_b0"
MANIFEST = PROJECT_ROOT / "data" / "manifest.csv"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "ecbm_efficientnet_b0_paper"


def make_loaders(num_workers):
    # Match the transforms and batch sampler in the authors' data/cub.py.
    normalize = transforms.Normalize(mean=[0.5] * 3, std=[2.0] * 3)
    train_transform = transforms.Compose([
        transforms.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
        transforms.RandomResizedCrop(DEFAULT_IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    valid_transform = transforms.Compose([
        transforms.CenterCrop(DEFAULT_IMAGE_SIZE),
        transforms.ToTensor(),
        normalize,
    ])
    train = Derm7ptDataset(str(MANIFEST), str(REPO_ROOT), split="train", transform=train_transform)
    valid = Derm7ptDataset(str(MANIFEST), str(REPO_ROOT), split="valid", transform=valid_transform)
    if (len(train), len(valid)) != (413, 203):
        raise ValueError("Expected 413 training and 203 validation cases in the Derm7pt manifest")
    labels = torch.as_tensor(train.df["diagnosis_binary"].to_numpy(), dtype=torch.long)
    weights = labels.bincount(minlength=2)[labels].double().reciprocal()
    sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    train_loader = DataLoader(train, batch_size=DEFAULT_BATCH_SIZE, sampler=sampler,
                              drop_last=True, num_workers=num_workers)
    valid_loader = DataLoader(valid, batch_size=INFERENCE_BATCH, shuffle=False, num_workers=num_workers)
    return train_loader, valid_loader


def author_loss(model, images, perturbed, labels, weights):
    # LitModel.training_step / validation_step with EBM_GL.forward(is_train=True). cy_augment changes the batch concept
    # tensor in place, and EBMLoss_concept runs after the forward pass, so L_xc and L_cy both see the perturbed concepts.
    # `perturbed` comes from perturb_concepts on the whole batch of 64: ceil(20% of cases) x ceil(20% of groups), each
    # selected group moved to a different state (the categorical counterpart of the author's binary flip).
    features = model.extract_features(images)
    class_loss = F.cross_entropy(-model.class_energies(features), labels)
    concept_loss = sum(F.cross_entropy(-energy, perturbed[:, group])
                       for group, energy in enumerate(model.concept_energies(features)))
    global_loss = F.cross_entropy(-model.global_class_energies(perturbed), labels)
    w_class, w_concept, w_global = weights
    total = w_class * class_loss + w_concept * concept_loss + w_global * global_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite ECBM training loss")
    return total, {"class": float(class_loss.detach()), "concept": float(concept_loss.detach()),
                   "global": float(global_loss.detach())}


def train_one_epoch(model, loader, optimizer, device, accumulate=1, max_batches=None):
    # One SGD step per batch of 64. With accumulate > 1 the batch (and its perturbation) is drawn exactly as without
    # accumulation and only the forward/backward pass is split; the gradient equals the batch-64 mean, but BatchNorm
    # statistics are computed over the micro-batches.
    model.train()
    totals, seen = {}, 0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        images, labels = batch["image"].to(device), batch["label"].to(device)
        perturbed = perturb_concepts(batch["concept_indices"].to(device), model.state_counts, *PERTURBATION)
        optimizer.zero_grad(set_to_none=True)
        size = -(-len(labels) // accumulate)
        for start in range(0, len(labels), size):
            part = slice(start, start + size)
            loss, parts = author_loss(model, images[part], perturbed[part], labels[part], TRAIN_WEIGHTS)
            (loss * len(labels[part]) / len(labels)).backward()
            for name, value in {"total": float(loss.detach()), **parts}.items():
                totals[name] = totals.get(name, 0.0) + value * len(labels[part])
        optimizer.step()
        seen += len(labels)
    return {name: value / seen for name, value in totals.items()}


@torch.no_grad()
def validation_loss(model, loader, device):
    # Logged only (the final model is the last epoch): unweighted 1:1:1, eval mode, perturbed concepts as in the author code.
    model.eval()
    total, seen = 0.0, 0
    for batch in loader:
        concepts = batch["concept_indices"].to(device)
        loss, _ = author_loss(model, batch["image"].to(device), perturb_concepts(concepts, model.state_counts, *PERTURBATION),
                              batch["label"].to(device), (1.0, 1.0, 1.0))
        total += float(loss) * len(batch["label"])
        seen += len(batch["label"])
    return total / seen


def run(seed, epochs, device_name, num_workers, output_root, accumulate=1, evaluate_only=False,
        max_train_batches=None, max_inference_steps=MAX_INFERENCE_STEPS):
    if epochs < 1 or (max_train_batches is not None and max_train_batches < 1) or max_inference_steps < 1:
        raise ValueError("Epoch and step limits must be positive")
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
        "model": "ecbm_efficientnet_b0_paper", "author_code": AUTHOR_CODE,
        "backbone": BACKBONE, "pretrained_weights": "ImageNet DEFAULT", "backbone_trainable": True,
        "seed": seed, "epochs": epochs, "batch_size": DEFAULT_BATCH_SIZE, "image_size": DEFAULT_IMAGE_SIZE,
        "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT,
        "optimizer": "SGD", "learning_rate": LEARNING_RATE, "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY,
        "scheduler": "ReduceLROnPlateau on train loss", "train_weights": TRAIN_WEIGHTS,
        "concept_perturbation": PERTURBATION, "class_or_concept_loss_weights": False,
        "concept_loss_targets": "perturbed concepts (author cy_augment modifies the batch tensor in place)",
        "validation_loss": "1:1:1 on perturbed concepts, eval mode, logged only",
        "train_sampler": "inverse class-frequency sampling with replacement", "train_drop_last": True,
        "transforms": "author CUB transforms", "final_checkpoint": "last", "concept_states": 28,
        "adaptations": ["EfficientNet-B0 backbone", "Derm7pt split and binary diagnosis",
                        "seven categorical concept groups with consistent state indices",
                        "perturbation moves a selected group to a different random state (author: binary flip)"]
                       + ([f"gradient accumulation {accumulate} x {DEFAULT_BATCH_SIZE // accumulate} "
                           "(same batches and gradient; BatchNorm over micro-batches)"] if accumulate > 1 else []),
        "gradient_accumulation": accumulate,
        "inference": {"optimizer": "Adam", "weights": INFERENCE_WEIGHTS, "batch_size": INFERENCE_BATCH,
                      **INFERENCE_SETTINGS, "stopping_energy": "mean E_class", "readout": "last step",
                      "max_steps_guard": max_inference_steps},
        "intervention_weights": INTERVENTION_WEIGHTS, "device": str(device),
        "deterministic_algorithms": "warn_only", "max_train_batches": max_train_batches,
    }

    if evaluate_only:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        validate_concept_schema(checkpoint, MANIFEST)
        if (checkpoint["epoch"] != epochs or checkpoint["config"]["seed"] != seed
                or checkpoint["manifest_fingerprint"] != fingerprint):
            raise ValueError("Checkpoint does not match the completed run and current manifest")
        model = build_model(BACKBONE, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        config = checkpoint["config"]
        history = checkpoint["history"]
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        model = build_model(BACKBONE, pretrained=True).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM,
                                    weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=10)
        history = []
        print(f"Derm7pt | {BACKBONE} | 28 states | hidden {HIDDEN_DIM} | batch {DEFAULT_BATCH_SIZE} "
              f"| {device} | output {run_dir}", flush=True)
        for epoch in range(1, epochs + 1):
            started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            losses = train_one_epoch(model, train_loader, optimizer, device, accumulate, max_batches=max_train_batches)
            scheduler.step(losses["total"])
            val_loss = validation_loss(model, valid_loader, device)
            history.append({"epoch": epoch, "lr": lr, "train_loss": losses, "validation_loss": val_loss,
                            "seconds": time.monotonic() - started})
            temp = checkpoint_path.with_suffix(".tmp")
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "config": config,
                        "history": history, "concept_schema": schema, "manifest_fingerprint": fingerprint}, temp)
            temp.replace(checkpoint_path)
            print(f"Epoch {epoch}/{epochs} | lr {lr:.0e} | train loss {losses['total']:.4f} "
                  f"(class {losses['class']:.3f}, concept {losses['concept']:.3f}, global {losses['global']:.3f}) "
                  f"| val loss {val_loss:.4f} | {history[-1]['seconds']:.0f}s", flush=True)

    if device.type == "mps":
        torch.mps.empty_cache()
    print("Evaluating validation and all 128 concept subsets", flush=True)
    evaluation = evaluate(model.to(device), valid_loader, valid_loader.dataset.df, observed_states, device,
                          max_steps=max_inference_steps)
    result = {"model": config["model"], "hyperparameters": config, "history": history,
              "concept_schema": schema, "manifest_fingerprint": fingerprint,
              "checkpoint_path": str(checkpoint_path.resolve()), "checkpoint_sha256": runtime.file_sha256(checkpoint_path),
              "evaluation_max_inference_steps": max_inference_steps, "test_evaluated": False, **evaluation}
    # Commit the complete JSON atomically and fail if another evaluator has already saved it.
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
    parser.add_argument("--max_inference_steps", type=int, default=MAX_INFERENCE_STEPS, help=argparse.SUPPRESS)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
