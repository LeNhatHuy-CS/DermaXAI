"""Run the Joint CBM of Koh et al. (2020) on Derm7pt with EfficientNet-B0.

Follows yewsiang/ConceptBottleneck (commit d6353f2), README "3. Joint" (Joint0.01Model):
- model (CUB/template_model.py): pooled backbone features -> dropout p = 0.5 -> one FC(features, 1) per binary
  attribute (weights truncated normal, std 0.1) -> the attribute logits go straight into a Linear task head
  (End2EndModel without ReLU/sigmoid; MLP with expand_dim 0). --use_sigmoid gives README "3b. Joint with sigmoid";
- loss (CUB/train.py, run_epoch, end2end): CE(y) + λ·Σ_i w_i·BCEWithLogits(c_i) with λ = 0.01 and
  w_i = n / n_pos_i − 1 on the training split (-weighted_loss multiple, passed as `weight`, not `pos_weight`),
  divided by 1 + λ·n_attributes (-normalize_loss); no class weights;
- SGD lr 1e-3, momentum 0.9, weight decay 4e-4, batch 64, StepLR(step 1000, gamma 0.1), plain shuffling with
  drop_last; checkpoint with the best validation task accuracy (argmax);
- CUB transforms of CUB/dataset.py (ColorJitter, RandomResizedCrop 299, flip; CenterCrop 299; mean 0.5, std 2);
- test-time intervention (CUB/tti.py, joint model): set the attributes of the intervened groups to the 95th (true)
  or 5th (false) percentile of their predicted logits on the evaluation split (0/1 with --use_sigmoid) and rerun the
  task head; we average all subsets of each size instead of 5 random draws.

Derm7pt adaptations: EfficientNet-B0 (no auxiliary head), 100 epochs, binary diagnosis; the 28 concept states are
the binary attributes (one-hot inside each of the 7 groups, like the CUB attribute groups) and the 7 groups are the
intervention groups; instance-level concept labels (no class-level majority voting, no visibility labels); a state
without training positives gets weight 0 (the author formula would divide by zero). Validation only: the test split is
never loaded.
"""

import argparse
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # derm7pt_binary/
REPO_ROOT = PROJECT_ROOT.parent                              # gốc repo, chứa Derm7pt/ (ảnh)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import runtime
from src.dataset import CONCEPT_NAMES, CONCEPT_NUM_CLASSES, Derm7ptDataset, compute_train_observed_states
from src.protocol import load_concept_schema, manifest_fingerprint, validate_concept_schema

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms

from src.metrics import compute_concept_metrics, compute_metrics
from src.selection import DEFAULT_THRESHOLD_METRIC, select_threshold

AUTHOR_CODE = {"repo": "https://github.com/yewsiang/ConceptBottleneck",
               "commit": "d6353f270702b92feb5b084a6fd065f891d583f8",
               "recipe": "README 3. Joint (Joint0.01Model); 3b with --use_sigmoid"}
BACKBONE = "efficientnet_b0"
MANIFEST = PROJECT_ROOT / "data" / "manifest.csv"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "cbm_efficientnet_b0_paper"
DEFAULT_EPOCHS = 100
BATCH_SIZE = 64
IMAGE_SIZE = 299
LEARNING_RATE = 1e-3
MOMENTUM = 0.9
WEIGHT_DECAY = 4e-4
ATTR_LOSS_WEIGHT = 0.01
SCHEDULER_STEP = 1000
LR_DECAY = 0.1
DROPOUT = 0.5          # F.dropout default in Inception3.forward
INIT_STD = 0.1         # Inception3 init: truncnorm(-2, 2, scale=0.1) for every Linear inside the backbone model
STATE_COUNTS = [CONCEPT_NUM_CLASSES[name] for name in CONCEPT_NAMES]
GROUP_SLICES = [slice(int(sum(STATE_COUNTS[:g])), int(sum(STATE_COUNTS[:g + 1]))) for g in range(len(STATE_COUNTS))]
N_ATTRIBUTES = sum(STATE_COUNTS)


class JointCBM(nn.Module):
    # ModelXtoCtoY: inception_v3(bottleneck=True) + MLP(expand_dim=0) inside End2EndModel. The 28 FC(features, 1)
    # heads are stored as one Linear(features, 28); each row is initialised and trained exactly like a separate head.
    def __init__(self, n_attributes=N_ATTRIBUTES, num_classes=2, pretrained=True, use_sigmoid=False,
                 backbone=BACKBONE, in_features=None, dropout=DROPOUT):
        super().__init__()
        if backbone == BACKBONE:
            network = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            in_features = network.classifier[1].in_features
            self.features = nn.Sequential(network.features, network.avgpool)
        elif backbone == "none":
            if not in_features:
                raise ValueError("backbone='none' requires in_features")
            self.features = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        self.dropout = dropout
        self.use_sigmoid = use_sigmoid
        self.attribute_fc = nn.Linear(in_features, n_attributes)
        with torch.no_grad():
            nn.init.trunc_normal_(self.attribute_fc.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD)
        self.class_fc = nn.Linear(n_attributes, num_classes)   # MLP(expand_dim=0) keeps PyTorch's default init

    def attribute_logits(self, images):
        features = torch.flatten(self.features(images), 1)
        return self.attribute_fc(F.dropout(features, p=self.dropout, training=self.training))

    def bottleneck(self, attribute_logits):
        # End2EndModel.forward_stage2: raw logits, or sigmoid with -use_sigmoid.
        return torch.sigmoid(attribute_logits) if self.use_sigmoid else attribute_logits

    def forward(self, images):
        logits = self.attribute_logits(images)
        return self.class_fc(self.bottleneck(logits)), logits


def attribute_targets(concept_indices):
    # Group state indices [B, 7] -> 28 binary attribute labels (one-hot inside each group).
    return torch.cat([F.one_hot(concept_indices[:, g], count) for g, count in enumerate(STATE_COUNTS)], 1).float()


def imbalance_weights(train_concept_indices):
    # dataset.find_class_imbalance(multiple_attr=True): n / n_pos − 1 per attribute; 0 when a state has no positives.
    positives = attribute_targets(train_concept_indices).sum(0)
    weights = len(train_concept_indices) / positives.clamp_min(1) - 1
    return torch.where(positives > 0, weights, torch.zeros_like(weights))


def joint_loss(class_logits, attribute_logits, labels, attributes, attribute_weights, attr_loss_weight=ATTR_LOSS_WEIGHT):
    # train.py run_epoch (end2end, no aux): losses = [CE(y)] + [λ·BCEWithLogitsLoss(weight=w_i)(c_i)];
    # total = sum(losses) / (1 + λ·n_attributes).
    class_loss = F.cross_entropy(class_logits, labels)
    per_attribute = F.binary_cross_entropy_with_logits(attribute_logits, attributes, reduction="none").mean(0)
    concept_loss = (attribute_weights * per_attribute).sum()
    total = (class_loss + attr_loss_weight * concept_loss) / (1 + attr_loss_weight * attribute_logits.shape[1])
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite CBM training loss")
    return total, {"class": float(class_loss.detach()), "concept": float(concept_loss.detach())}


def make_loaders(num_workers):
    normalize = transforms.Normalize(mean=[0.5] * 3, std=[2.0] * 3)
    train_transform = transforms.Compose([
        transforms.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
        transforms.RandomResizedCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    valid_transform = transforms.Compose([transforms.CenterCrop(IMAGE_SIZE), transforms.ToTensor(), normalize])
    train = Derm7ptDataset(str(MANIFEST), str(REPO_ROOT), split="train", transform=train_transform)
    valid = Derm7ptDataset(str(MANIFEST), str(REPO_ROOT), split="valid", transform=valid_transform)
    if (len(train), len(valid)) != (413, 203):
        raise ValueError("Expected 413 training and 203 validation cases in the Derm7pt manifest")
    # dataset.load_data without -resampling: shuffle + drop_last for training, fixed order for evaluation.
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=num_workers)
    valid_loader = DataLoader(valid, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers)
    return train_loader, valid_loader


def train_concept_indices(dataset):
    return torch.as_tensor(np.stack([dataset.df[name].map(dataset.label_mapping[name]).to_numpy()
                                     for name in CONCEPT_NAMES], 1), dtype=torch.long)


def train_one_epoch(model, loader, optimizer, device, attribute_weights, attr_loss_weight=ATTR_LOSS_WEIGHT,
                    accumulate=1, max_batches=None):
    # One SGD step per batch of 64; with accumulate > 1 the forward/backward pass is split and every loss term is a
    # batch mean, so the gradient equals the batch-64 gradient (BatchNorm statistics come from the micro-batches).
    model.train()
    totals, seen, correct = {}, 0, 0
    weights = attribute_weights.to(device)
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        images, labels = batch["image"].to(device), batch["label"].to(device)
        attributes = attribute_targets(batch["concept_indices"]).to(device)
        optimizer.zero_grad(set_to_none=True)
        size = -(-len(labels) // accumulate)
        for start in range(0, len(labels), size):
            part = slice(start, start + size)
            class_logits, attribute_logits = model(images[part])
            loss, parts = joint_loss(class_logits, attribute_logits, labels[part], attributes[part], weights,
                                     attr_loss_weight)
            (loss * len(labels[part]) / len(labels)).backward()
            correct += int((class_logits.argmax(1) == labels[part]).sum())
            for name, value in {"total": float(loss.detach()), **parts}.items():
                totals[name] = totals.get(name, 0.0) + value * len(labels[part])
        optimizer.step()
        seen += len(labels)
    return {**{name: value / seen for name, value in totals.items()}, "accuracy": correct / seen}


@torch.no_grad()
def validate(model, loader, device, attribute_weights, attr_loss_weight=ATTR_LOSS_WEIGHT):
    # The validation pass of train.py: same loss, eval mode; task accuracy selects the checkpoint.
    model.eval()
    total, seen, correct = 0.0, 0, 0
    weights = attribute_weights.to(device)
    for batch in loader:
        labels = batch["label"].to(device)
        class_logits, attribute_logits = model(batch["image"].to(device))
        loss, _ = joint_loss(class_logits, attribute_logits, labels, attribute_targets(batch["concept_indices"]).to(device),
                             weights, attr_loss_weight)
        total += float(loss) * len(labels)
        correct += int((class_logits.argmax(1) == labels).sum())
        seen += len(labels)
    return {"loss": total / seen, "accuracy": correct / seen}


@torch.no_grad()
def predict_attributes(model, loader, device):
    model.eval()
    logits, labels, concepts = [], [], []
    for batch in loader:
        logits.append(model.attribute_logits(batch["image"].to(device)).cpu())
        labels.append(batch["label"])
        concepts.append(batch["concept_indices"])
    return torch.cat(logits), torch.cat(labels), torch.cat(concepts)


def replacement_values(attribute_logits, use_sigmoid):
    # tti.py: ptl_5 / ptl_95 of each attribute's predicted logit on the evaluation split; 0 / 1 for the sigmoid model.
    if use_sigmoid:
        return torch.zeros(attribute_logits.shape[1]), torch.ones(attribute_logits.shape[1])
    values = attribute_logits.numpy()
    return (torch.as_tensor(np.percentile(values, 5, axis=0), dtype=torch.float32),
            torch.as_tensor(np.percentile(values, 95, axis=0), dtype=torch.float32))


def intervene(stage2_inputs, attributes_true, groups, low, high):
    corrected = stage2_inputs.clone()
    for group in groups:
        part = GROUP_SLICES[group]
        truth = attributes_true[:, part]
        corrected[:, part] = (1 - truth) * low[part] + truth * high[part]
    return corrected


@torch.no_grad()
def evaluate(model, valid_loader, valid_df, train_observed_states, device, threshold_metric=DEFAULT_THRESHOLD_METRIC):
    attribute_logits, labels, concepts_true = predict_attributes(model, valid_loader, device)
    head = model.class_fc.cpu().eval()
    stage2_inputs = model.bottleneck(attribute_logits)
    probabilities = head(stage2_inputs).softmax(1).numpy()
    scores = probabilities[:, 1]
    labels_np = labels.numpy()
    threshold, _ = select_threshold(labels_np, scores, threshold_metric)

    attributes_true = attribute_targets(concepts_true)
    attribute_accuracy = float(((attribute_logits.sigmoid() >= 0.5).float() == attributes_true).float().mean())
    concept_pred = np.stack([attribute_logits[:, part].argmax(1).numpy() for part in GROUP_SLICES], 1)
    concepts_np = concepts_true.numpy()
    concept_metrics = compute_concept_metrics({c: concepts_np[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                                              {c: concept_pred[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                                              CONCEPT_NUM_CLASSES, train_observed_states=train_observed_states)
    concept_metrics["binary_attribute_accuracy"] = attribute_accuracy   # analysis.binary_accuracy over 28 attributes

    low, high = replacement_values(attribute_logits, model.use_sigmoid)
    curve, rows = [], []
    for size in range(len(CONCEPT_NAMES) + 1):
        f1_argmax, f1_threshold, auc = [], [], []
        for subset in combinations(range(len(CONCEPT_NAMES)), size):
            result = head(intervene(stage2_inputs, attributes_true, subset, low, high)).softmax(1).numpy()
            at_argmax = compute_metrics(labels_np, result.argmax(1), result[:, 1])
            at_threshold = compute_metrics(labels_np, (result[:, 1] >= threshold).astype(int), result[:, 1])
            f1_argmax.append(at_argmax["f1_macro"])
            f1_threshold.append(at_threshold["f1_macro"])
            auc.append(at_argmax["roc_auc"])
            rows.append({"groups": [CONCEPT_NAMES[g] for g in subset], "m": size,
                         "f1_macro_argmax": at_argmax["f1_macro"], "f1_macro_threshold": at_threshold["f1_macro"],
                         "roc_auc": at_argmax["roc_auc"]})
        curve.append({"m": size, "num_subsets": len(f1_argmax), "f1_macro_argmax": float(np.mean(f1_argmax)),
                      "f1_macro_threshold": float(np.mean(f1_threshold)), "roc_auc": float(np.mean(auc))})
    early = curve[1:4]
    group_probabilities = [attribute_logits[:, part].sigmoid().numpy() for part in GROUP_SLICES]
    concepts_record = {"true": {c: concepts_np[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                       "pred": {c: concept_pred[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                       "probabilities": {c: group_probabilities[i] for i, c in enumerate(CONCEPT_NAMES)}}
    return {
        "decision_threshold": float(threshold),
        "validation_metrics_official_argmax": compute_metrics(labels_np, probabilities.argmax(1), scores),
        "validation_metrics": compute_metrics(labels_np, (scores >= threshold).astype(int), scores),
        "validation_concept_metrics": concept_metrics,
        "concept_readout": "argmax of the attribute logits inside each group; per-state values are sigmoids",
        "intervention": {
            "procedure": ("tti.py joint model: intervened groups set to 0/1 (sigmoid model)" if model.use_sigmoid else
                          "tti.py joint model: intervened groups set to the 95th (true state) / 5th (other states) "
                          "percentile of the attribute logits on the validation split")
                         + "; task head rerun; all subsets of each size averaged; k = 0 is the unintervened model",
            "replacement_low": low.tolist(), "replacement_high": high.tolist(),
            "threshold_policy": "fixed at the unintervened validation threshold",
            "curve": curve,
            "roc_auc_k1_3": float(np.mean([e["roc_auc"] for e in early])),
            "f1_macro_k1_3_argmax": float(np.mean([e["f1_macro_argmax"] for e in early])),
            "f1_macro_k1_3_threshold": float(np.mean([e["f1_macro_threshold"] for e in early])),
            "f1_macro_k7_argmax": curve[-1]["f1_macro_argmax"],
            "f1_macro_k7_threshold": curve[-1]["f1_macro_threshold"],
            "subsets": rows,
        },
        "validation_predictions": runtime.sample_prediction_records(valid_df, (scores >= threshold).astype(int),
                                                                    scores, concepts_record),
    }


def run_name(seed, epochs, accumulate, use_sigmoid, attr_loss_weight):
    return (f"seed{seed}_e{epochs}" + ("_sigmoid" if use_sigmoid else "")
            + (f"_lam{attr_loss_weight:g}" if attr_loss_weight != ATTR_LOSS_WEIGHT else "")
            + (f"_acc{accumulate}" if accumulate > 1 else ""))


def run(seed, epochs, device_name, num_workers, output_root, accumulate=1, use_sigmoid=False,
        attr_loss_weight=ATTR_LOSS_WEIGHT, evaluate_only=False, max_train_batches=None):
    if epochs < 1 or (max_train_batches is not None and max_train_batches < 1):
        raise ValueError("Epoch and batch limits must be positive")
    if accumulate < 1 or BATCH_SIZE % accumulate:
        raise ValueError(f"accumulate must divide the batch size {BATCH_SIZE}")
    if not np.isfinite(attr_loss_weight) or attr_loss_weight < 0:
        raise ValueError("attr_loss_weight must be finite and non-negative")
    run_dir = Path(output_root) / run_name(seed, epochs, accumulate, use_sigmoid, attr_loss_weight)
    checkpoint_path = run_dir / "best.pth"
    results_path = run_dir / "validation.json"
    if results_path.exists():
        raise FileExistsError(f"Results already exist: {results_path}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    runtime.set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = runtime.get_device(device_name)
    schema = load_concept_schema(MANIFEST)
    if schema["total_states"] != N_ATTRIBUTES:
        raise ValueError("Expected the original Derm7pt schema with 28 concept states")
    fingerprint = manifest_fingerprint(MANIFEST)
    train_loader, valid_loader = make_loaders(num_workers)
    train = train_loader.dataset
    observed_states = compute_train_observed_states(train.df, train.label_mapping)
    attribute_weights = imbalance_weights(train_concept_indices(train))
    config = {
        "model": "cbm_efficientnet_b0_paper", "author_code": AUTHOR_CODE, "variant": "Joint" + (" sigmoid" if use_sigmoid else ""),
        "backbone": BACKBONE, "pretrained_weights": "ImageNet DEFAULT", "backbone_trainable": True,
        "seed": seed, "epochs": epochs, "batch_size": BATCH_SIZE, "image_size": IMAGE_SIZE,
        "dropout": DROPOUT, "attribute_init": f"truncated normal std {INIT_STD} (±2 std)", "task_head": "Linear(28, 2)",
        "bottleneck": "sigmoid" if use_sigmoid else "logits",
        "optimizer": "SGD", "learning_rate": LEARNING_RATE, "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY,
        "scheduler": f"StepLR(step_size={SCHEDULER_STEP}, gamma={LR_DECAY})", "attr_loss_weight": attr_loss_weight,
        "normalize_loss": f"divide by 1 + {attr_loss_weight}·{N_ATTRIBUTES}",
        "attribute_loss_weights": {"rule": "n / n_pos − 1 on the training split, 0 without positives",
                                   "values": attribute_weights.tolist()},
        "class_weights": False, "train_sampler": "shuffle", "train_drop_last": True,
        "transforms": "CUB/dataset.py transforms", "checkpoint_selection": "best validation task accuracy (argmax)",
        "concept_states": N_ATTRIBUTES,
        "adaptations": ["EfficientNet-B0 backbone without auxiliary head", "Derm7pt split and binary diagnosis",
                        f"{epochs} epochs", "28 concept states as binary attributes in 7 intervention groups",
                        "instance-level concept labels", "attributes without training positives get loss weight 0",
                        "intervention averages all subsets of each size"]
                       + ([f"gradient accumulation {accumulate} x {BATCH_SIZE // accumulate} "
                           "(same batches and gradient; BatchNorm over micro-batches)"] if accumulate > 1 else []),
        "gradient_accumulation": accumulate, "device": str(device), "deterministic_algorithms": "warn_only",
        "max_train_batches": max_train_batches,
    }

    model = JointCBM(pretrained=not evaluate_only, use_sigmoid=use_sigmoid)
    if evaluate_only:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        validate_concept_schema(checkpoint, MANIFEST)
        if checkpoint["config"]["seed"] != seed or checkpoint["manifest_fingerprint"] != fingerprint:
            raise ValueError("Checkpoint does not match the requested run and current manifest")
        model.load_state_dict(checkpoint["model_state_dict"])
        config, history, best_epoch = checkpoint["config"], checkpoint["history"], checkpoint["epoch"]
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        model = model.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=SCHEDULER_STEP, gamma=LR_DECAY)
        history, best_accuracy, best_epoch = [], 0.0, -1
        print(f"Derm7pt | Joint CBM ({config['bottleneck']}) | {BACKBONE} | λ {attr_loss_weight} | batch {BATCH_SIZE} "
              f"| {device} | output {run_dir}", flush=True)
        for epoch in range(epochs):        # train.py counts epochs from 0
            started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            train_stats = train_one_epoch(model, train_loader, optimizer, device, attribute_weights, attr_loss_weight,
                                          accumulate, max_batches=max_train_batches)
            val_stats = validate(model, valid_loader, device, attribute_weights, attr_loss_weight)
            improved = best_accuracy < val_stats["accuracy"]
            if improved:
                best_accuracy, best_epoch = val_stats["accuracy"], epoch
            history.append({"epoch": epoch, "lr": lr, "train": train_stats, "validation": val_stats,
                            "best": improved, "seconds": time.monotonic() - started})
            if improved:
                temp = checkpoint_path.with_suffix(".tmp")
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "config": config,
                            "history": history, "concept_schema": schema, "manifest_fingerprint": fingerprint}, temp)
                temp.replace(checkpoint_path)
            scheduler.step()
            print(f"Epoch {epoch}/{epochs - 1} | lr {lr:.0e} | train loss {train_stats['total']:.4f} "
                  f"(class {train_stats['class']:.3f}, concept {train_stats['concept']:.3f}) acc {train_stats['accuracy']:.3f} "
                  f"| val loss {val_stats['loss']:.4f} acc {val_stats['accuracy']:.3f}"
                  f"{' [best]' if improved else ''} | {history[-1]['seconds']:.0f}s", flush=True)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])

    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"Evaluating validation at best epoch {best_epoch} and all 128 concept subsets", flush=True)
    evaluation = evaluate(model.to(device), valid_loader, valid_loader.dataset.df, observed_states, device)
    result = {"model": config["model"], "hyperparameters": config, "history": history, "best_epoch": best_epoch,
              "concept_schema": schema, "manifest_fingerprint": fingerprint,
              "checkpoint_path": str(checkpoint_path.resolve()), "checkpoint_sha256": runtime.file_sha256(checkpoint_path),
              "test_evaluated": False, **evaluation}
    with TemporaryDirectory(dir=run_dir) as staging:
        staged_results = Path(staging) / results_path.name
        runtime.save_json(staged_results, result)
        os.link(staged_results, results_path)
    print(f"Validation saved to {results_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--device", dest="device_name", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--accumulate", type=int, default=1,
                        help="Split each batch of 64 into N forward/backward passes when GPU memory is short (e.g. 4)")
    parser.add_argument("--use_sigmoid", action="store_true", help="README 3b: sigmoid between x -> c and c -> y")
    parser.add_argument("--attr_loss_weight", type=float, default=ATTR_LOSS_WEIGHT, help="λ (paper sweeps it)")
    parser.add_argument("--evaluate_only", action="store_true", help="Evaluate an existing best checkpoint")
    parser.add_argument("--max_train_batches", type=int, help=argparse.SUPPRESS)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
