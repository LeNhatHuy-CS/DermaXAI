"""Run the standard (black-box) model of Koh et al. (2020) on Derm7pt with EfficientNet-B0.

Follows yewsiang/ConceptBottleneck (commit d6353f2), README "4b. Standard, No Bottleneck" (train_X_to_y):
- model (ModelXtoY = inception_v3 with all_fc): pooled backbone features -> dropout p = 0.5 -> Linear(features, 2),
  weights truncated normal std 0.1 (Inception3 init); no concepts;
- loss: cross-entropy, no class weights;
- SGD lr 0.01, momentum 0.9, weight decay 4e-4, batch 64; StepLR(step 20, gamma 0.1) stepped with the epoch index
  until stop_epoch = log(MIN_LR / lr) / log(0.1) * 20 = 40 (MIN_LR = 1e-4), i.e. lr 0.01 -> 1e-3 -> 1e-4;
  plain shuffling with drop_last; checkpoint with the best validation accuracy (argmax);
- CUB transforms of CUB/dataset.py (shared with the CBM runner).
Derm7pt adaptations: EfficientNet-B0 (no auxiliary head), 100 epochs, binary diagnosis. Validation only.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # derm7pt_binary/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import runtime
from src.protocol import load_concept_schema, manifest_fingerprint, validate_concept_schema

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from experiments.run_cbm_efficientnet_b0_paper import (AUTHOR_CODE as CBM_AUTHOR_CODE, BATCH_SIZE, DEFAULT_EPOCHS,
                                                       DROPOUT, IMAGE_SIZE, INIT_STD, MANIFEST, MOMENTUM, make_loaders)
from src.metrics import compute_metrics
from src.selection import DEFAULT_THRESHOLD_METRIC, select_threshold

AUTHOR_CODE = {**CBM_AUTHOR_CODE, "recipe": "README 4b. Standard, No Bottleneck (train_X_to_y)"}
BACKBONE = "efficientnet_b0"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "blackbox_efficientnet_b0_paper"
LEARNING_RATE = 0.01
WEIGHT_DECAY = 4e-4
SCHEDULER_STEP = 20
LR_DECAY = 0.1
MIN_LR = 1e-4
STOP_EPOCH = int(math.log(MIN_LR / LEARNING_RATE) / math.log(LR_DECAY)) * SCHEDULER_STEP   # train.py: 40


class StandardModel(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, backbone=BACKBONE, in_features=None, dropout=DROPOUT):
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
        self.fc = nn.Linear(in_features, num_classes)
        with torch.no_grad():
            nn.init.trunc_normal_(self.fc.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD)

    def forward(self, images):
        features = torch.flatten(self.features(images), 1)
        return self.fc(F.dropout(features, p=self.dropout, training=self.training))


def learning_rate_after(epoch):
    # scheduler.step(epoch) at the end of every epoch <= stop_epoch: closed-form StepLR value for the next epoch.
    return LEARNING_RATE * LR_DECAY ** (min(epoch, STOP_EPOCH) // SCHEDULER_STEP)


def train_one_epoch(model, loader, optimizer, device, accumulate=1, max_batches=None):
    model.train()
    total, seen, correct = 0.0, 0, 0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        images, labels = batch["image"].to(device), batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        size = -(-len(labels) // accumulate)
        for start in range(0, len(labels), size):
            part = slice(start, start + size)
            logits = model(images[part])
            loss = F.cross_entropy(logits, labels[part])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            (loss * len(labels[part]) / len(labels)).backward()
            correct += int((logits.argmax(1) == labels[part]).sum())
            total += float(loss.detach()) * len(labels[part])
        optimizer.step()
        seen += len(labels)
    return {"loss": total / seen, "accuracy": correct / seen}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for batch in loader:
        logits.append(model(batch["image"].to(device)).cpu())
        labels.append(batch["label"])
    return torch.cat(logits), torch.cat(labels).numpy()


def validate(model, loader, device):
    logits, labels = predict(model, loader, device)
    return {"loss": float(F.cross_entropy(logits, torch.as_tensor(labels))),
            "accuracy": float((logits.argmax(1).numpy() == labels).mean())}


def evaluate(model, valid_loader, valid_df, device, threshold_metric=DEFAULT_THRESHOLD_METRIC):
    logits, labels = predict(model, valid_loader, device)
    probabilities = logits.softmax(1).double().numpy()
    scores = probabilities[:, 1]
    threshold, _ = select_threshold(labels, scores, threshold_metric)
    return {
        "decision_threshold": float(threshold),
        "validation_metrics_official_argmax": compute_metrics(labels, probabilities.argmax(1), scores),
        "validation_metrics": compute_metrics(labels, (scores >= threshold).astype(int), scores),
        "validation_predictions": runtime.sample_prediction_records(valid_df, (scores >= threshold).astype(int), scores),
    }


def run(seed, epochs, device_name, num_workers, output_root, accumulate=1, evaluate_only=False, max_train_batches=None):
    if epochs < 1 or (max_train_batches is not None and max_train_batches < 1):
        raise ValueError("Epoch and batch limits must be positive")
    if accumulate < 1 or BATCH_SIZE % accumulate:
        raise ValueError(f"accumulate must divide the batch size {BATCH_SIZE}")
    run_dir = Path(output_root) / (f"seed{seed}_e{epochs}" + (f"_acc{accumulate}" if accumulate > 1 else ""))
    checkpoint_path = run_dir / "best.pth"
    results_path = run_dir / "validation.json"
    if results_path.exists():
        raise FileExistsError(f"Results already exist: {results_path}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    runtime.set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = runtime.get_device(device_name)
    schema = load_concept_schema(MANIFEST)
    fingerprint = manifest_fingerprint(MANIFEST)
    train_loader, valid_loader = make_loaders(num_workers)
    config = {
        "model": "blackbox_efficientnet_b0_paper", "author_code": AUTHOR_CODE,
        "backbone": BACKBONE, "pretrained_weights": "ImageNet DEFAULT", "backbone_trainable": True,
        "seed": seed, "epochs": epochs, "batch_size": BATCH_SIZE, "image_size": IMAGE_SIZE, "dropout": DROPOUT,
        "head": f"Linear(1280, 2), truncated normal std {INIT_STD} (±2 std)",
        "optimizer": "SGD", "learning_rate": LEARNING_RATE, "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY,
        "scheduler": f"StepLR(step_size={SCHEDULER_STEP}, gamma={LR_DECAY}) stepped while epoch <= {STOP_EPOCH} "
                     f"(min lr {MIN_LR})",
        "class_weights": False, "train_sampler": "shuffle", "train_drop_last": True,
        "transforms": "CUB/dataset.py transforms", "checkpoint_selection": "best validation accuracy (argmax)",
        "adaptations": ["EfficientNet-B0 backbone without auxiliary head", "Derm7pt split and binary diagnosis",
                        f"{epochs} epochs"]
                       + ([f"gradient accumulation {accumulate} x {BATCH_SIZE // accumulate} "
                           "(same batches and gradient; BatchNorm over micro-batches)"] if accumulate > 1 else []),
        "gradient_accumulation": accumulate, "device": str(device), "deterministic_algorithms": "warn_only",
        "max_train_batches": max_train_batches,
    }

    model = StandardModel(pretrained=not evaluate_only)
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
        history, best_accuracy, best_epoch = [], 0.0, -1
        print(f"Derm7pt | Standard (black-box) | {BACKBONE} | batch {BATCH_SIZE} | {device} | output {run_dir}", flush=True)
        for epoch in range(epochs):        # train.py counts epochs from 0
            started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            train_stats = train_one_epoch(model, train_loader, optimizer, device, accumulate, max_batches=max_train_batches)
            val_stats = validate(model, valid_loader, device)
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
            if epoch <= STOP_EPOCH:
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate_after(epoch)
            print(f"Epoch {epoch}/{epochs - 1} | lr {lr:.0e} | train loss {train_stats['loss']:.4f} "
                  f"acc {train_stats['accuracy']:.3f} | val loss {val_stats['loss']:.4f} acc {val_stats['accuracy']:.3f}"
                  f"{' [best]' if improved else ''} | {history[-1]['seconds']:.0f}s", flush=True)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])

    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"Evaluating validation at best epoch {best_epoch}", flush=True)
    evaluation = evaluate(model.to(device), valid_loader, valid_loader.dataset.df, device)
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
    parser.add_argument("--evaluate_only", action="store_true", help="Evaluate an existing best checkpoint")
    parser.add_argument("--max_train_batches", type=int, help=argparse.SUPPRESS)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
