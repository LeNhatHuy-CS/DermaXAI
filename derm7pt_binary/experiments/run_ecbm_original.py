# Runner "ECBM gốc" trên Derm7pt: bám mã công bố xmed-lab/ECBM (commit d38c43a) để làm baseline so sánh.
#
# Giống mã gốc (configs/cub.json, cub_inference.json, main.py, LitModel.py, GradientInference.py):
#   - ba mạng năng lượng của src/ecbm.py (đã đối chiếu số với mã gốc), hidden 512, dropout 0.2;
#   - ResNet101 ImageNet V2 train cùng mô hình, ảnh 299;
#   - SGD lr 0.01, momentum 0.9, weight decay 4e-5 trên mọi tham số; batch 64; 300 epoch, không dừng sớm;
#     ReduceLROnPlateau theo loss train (factor 0.1, patience 10);
#   - loss 3:1:1, không cân bằng lớp/trạng thái; xáo trộn 20% ca × 20% concept cho E_global;
#   - dùng checkpoint của epoch cuối (README: "change trained_weight to the last ckpt");
#   - suy luận gradient 1:1:0.01 (Adam lr 0.1, dừng theo E_class trung bình của batch 64, patience 10, delta 1);
#   - can thiệp hai vòng: vòng 2 chỉ còn E_global với trọng số 0:0:3.
# Khác bắt buộc vì Derm7pt (ghi vào config của từng run):
#   - 7 nhóm concept categorical (mặc định D4a) thay cho concept nhị phân;
#   - chỉ số trạng thái dùng nhất quán giữa nhánh ảnh–concept và nhánh global (mã gốc đảo ở nhánh global,
#     không có phiên bản categorical tương ứng);
#   - tiền xử lý ảnh Derm7pt chung của dự án (letterbox) thay cho pipeline CUB;
#   - trộn ngẫu nhiên như loader AWA2/CelebA của tác giả, không dùng lấy mẫu cân bằng của loader CUB (từ CBM).
# Tùy chọn --accumulate chia batch 64 thành nhiều lần cộng dồn gradient khi thiếu bộ nhớ (ghi vào tên cấu hình).
# Đánh giá trên validation 203 ca, dùng chung với các mô hình khác: Macro F1 ở quyết định argmax của mã gốc và ở
# ngưỡng chọn trên validation (giao thức bảng chính); can thiệp mọi tập con k = 0..7 nhóm. Không chấm test.
import argparse
import os
import platform
import sys
import time
from itertools import combinations
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # derm7pt_binary/
REPO_ROOT = os.path.dirname(PROJECT_ROOT)                                    # gốc repo, chứa Derm7pt/ (ảnh)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import src.dataset trước sklearn để tránh xung đột thư viện OpenMP trên một số nền tảng.
from src.dataset import CONCEPT_NAMES, CONCEPT_NUM_CLASSES, compute_train_observed_states, get_dataloaders
from src import runtime

import numpy as np
import torch
import torchvision

from src.ecbm import CategoricalECBM, ecbm_training_loss, official_gradient_inference, official_intervention
from src.metrics import compute_concept_metrics, compute_metrics
from src.protocol import concept_schema_name, concept_schema_suffix, load_concept_schema, manifest_fingerprint
from src.selection import DEFAULT_THRESHOLD_METRIC, image_size_suffix, select_threshold, threshold_selection_name
from src.transforms import image_size_config, image_size_hw

AUTHOR_CODE = {"repo": "https://github.com/xmed-lab/ECBM", "commit": "d38c43aeb22a44465aa5344af5a3b7bad72211ae"}
DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_IMAGE_SIZE, DEFAULT_BACKBONE = 300, 64, 299, "resnet101"
DEFAULT_SEED = 42
DEFAULT_MANIFEST = os.path.join(PROJECT_ROOT, "data", "d4a", "manifest.csv")
BACKBONE_NAMES = {"resnet101": "ResNet101 (ImageNet V2)", "efficientnet_b0": "EfficientNet-B0 (ImageNet)"}
HIDDEN_DIM, DROPOUT = 512, 0.2
LEARNING_RATE, MOMENTUM, WEIGHT_DECAY = 0.01, 0.9, 4e-5
TRAIN_WEIGHTS = (3.0, 1.0, 1.0)           # λ_xy, λ_xc, λ_cy khi train
PERTURBATION = (0.2, 0.2)                 # tỷ lệ ca, tỷ lệ nhóm concept bị xáo trộn cho E_global
INFERENCE_WEIGHTS = (1.0, 1.0, 0.01)      # cub_inference.json
INTERVENTION_WEIGHTS = (0.0, 0.0, 3.0)    # GradientInference.inference, vòng 2
INFERENCE_SETTINGS = {"lr": 0.1, "patience": 10, "delta": 1.0}
INFERENCE_BATCH = 64
MAX_INFERENCE_STEPS = 10000               # mã gốc không giới hạn; chỉ để chặn vòng lặp vô hạn
AUGMENTATION_PRESET = "legacy_letterbox"


def configuration_name(backbone, epochs, batch_size, accumulate, image_size, schema):
    name = f"{backbone}_original_e{epochs}_b{batch_size}" + (f"_acc{accumulate}" if accumulate > 1 else "")
    return name + image_size_suffix(image_size) + concept_schema_suffix(schema)


def default_paths(seed, configuration):
    folder = ("derm7pt", "ecbm_original", configuration)
    return (os.path.join(PROJECT_ROOT, "checkpoints", *folder, f"seed{seed}.pth"),
            os.path.join(PROJECT_ROOT, "results", *folder, f"seed{seed}.json"))


def build_model(backbone, pretrained):
    return CategoricalECBM(CONCEPT_NAMES, CONCEPT_NUM_CLASSES, num_classes=2, pretrained=pretrained,
                           hidden_dim=HIDDEN_DIM, dropout=DROPOUT, backbone=backbone)


def train_one_epoch(model, loader, optimizer, device, accumulate=1, max_batches=None) -> Dict[str, float]:
    # Loss của mã gốc: 3·CE(E_class) + ΣCE(E_concept) + CE(E_global(c̃)), không trọng số lớp/trạng thái.
    model.train()
    batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    totals, seen = {}, 0
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(loader):
        if index >= batches:
            break
        labels = batch["label"].to(device)
        loss, parts = ecbm_training_loss(model, batch["image"].to(device), batch["concept_indices"].to(device),
                                         labels, TRAIN_WEIGHTS, PERTURBATION)
        (loss / accumulate).backward()
        if (index + 1) % accumulate == 0 or index + 1 == batches:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for name, value in {"total": float(loss.detach()), **parts}.items():
            totals[name] = totals.get(name, 0.0) + value * len(labels)
        seen += len(labels)
    return {name: value / seen for name, value in totals.items()}


@torch.no_grad()
def validation_loss(model, loader, device) -> float:
    # Như LitModel.validation_step: tổng ba loss không trọng số; chỉ để theo dõi, không dùng chọn checkpoint.
    model.eval()
    total, seen = 0.0, 0
    for batch in loader:
        loss, _ = ecbm_training_loss(model, batch["image"].to(device), batch["concept_indices"].to(device),
                                     batch["label"].to(device), (1.0, 1.0, 1.0), PERTURBATION)
        total += float(loss) * len(batch["label"])
        seen += len(batch["label"])
    return total / seen


@torch.no_grad()
def extract(model, loader, device):
    model.eval()
    features, labels, concepts = [], [], []
    for batch in loader:
        features.append(model.extract_features(batch["image"].to(device)).cpu())
        labels.append(batch["label"])
        concepts.append(batch["concept_indices"])
    return torch.cat(features), torch.cat(labels).numpy(), torch.cat(concepts)


def first_round(model, features, max_steps=MAX_INFERENCE_STEPS) -> List[Dict[str, Any]]:
    # Suy luận gradient theo từng batch 64 ca, đúng thứ tự tập dữ liệu như mã gốc.
    return [official_gradient_inference(model, features[start:start + INFERENCE_BATCH], INFERENCE_WEIGHTS,
                                        max_steps=max_steps, **INFERENCE_SETTINGS)
            for start in range(0, len(features), INFERENCE_BATCH)]


def intervened(model, features, rounds, concepts_true, groups, max_steps=MAX_INFERENCE_STEPS) -> List[Dict[str, Any]]:
    outputs = []
    for index, start in enumerate(range(0, len(features), INFERENCE_BATCH)):
        clamp = {group: concepts_true[start:start + INFERENCE_BATCH, group] for group in groups}
        outputs.append(official_intervention(model, features[start:start + INFERENCE_BATCH], rounds[index], clamp,
                                             INTERVENTION_WEIGHTS, max_steps=max_steps, **INFERENCE_SETTINGS))
    return outputs


def merge(outputs):
    class_probabilities = torch.cat([o["class_probabilities"] for o in outputs]).double().numpy()
    return {"class_probabilities": np.clip(class_probabilities, 0.0, 1.0),
            "concept_probabilities": [torch.cat([o["concept_probabilities"][g] for o in outputs]).numpy()
                                      for g in range(len(outputs[0]["concept_probabilities"]))],
            "steps": [o["steps"] for o in outputs], "stopped_early": [o["stopped_early"] for o in outputs]}


def step_summary(merged):
    steps = merged["steps"]
    return {"min": int(min(steps)), "max": int(max(steps)), "mean": float(np.mean(steps)),
            "all_stopped_by_rule": bool(all(merged["stopped_early"]))}


def evaluate(model, valid_loader, valid_df, train_observed_states, device, threshold_metric=DEFAULT_THRESHOLD_METRIC,
             max_steps=MAX_INFERENCE_STEPS) -> Dict[str, Any]:
    features, labels, concepts_true = extract(model, valid_loader, device)
    model.cpu().eval()   # suy luận chỉ dùng các đầu năng lượng; CPU ổn định và nhanh với các phép nhỏ lặp nhiều lần
    rounds = first_round(model, features, max_steps)
    merged = merge(rounds)
    probabilities = merged["class_probabilities"]
    scores = probabilities[:, 1]
    threshold, _ = select_threshold(labels, scores, threshold_metric)
    concept_pred = np.stack([p.argmax(1) for p in merged["concept_probabilities"]], axis=1)
    concepts_np = concepts_true.numpy()
    concept_metrics = compute_concept_metrics({c: concepts_np[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                                              {c: concept_pred[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                                              CONCEPT_NUM_CLASSES, train_observed_states=train_observed_states)

    # Can thiệp mọi tập con nhóm concept; ngưỡng giữ nguyên như khi chưa can thiệp.
    curve, rows, intervention_steps = [], [], []
    for size in range(len(CONCEPT_NAMES) + 1):
        f1_argmax, f1_threshold, auc = [], [], []
        for subset in combinations(range(len(CONCEPT_NAMES)), size):
            if size == 0:
                result_probabilities = probabilities
            else:
                result = merge(intervened(model, features, rounds, concepts_true, subset, max_steps))
                result_probabilities = result["class_probabilities"]
                intervention_steps.extend(result["steps"])
            subset_scores = result_probabilities[:, 1]
            at_argmax = compute_metrics(labels, result_probabilities.argmax(1), subset_scores)
            at_threshold = compute_metrics(labels, (subset_scores >= threshold).astype(int), subset_scores)
            f1_argmax.append(at_argmax["f1_macro"])
            f1_threshold.append(at_threshold["f1_macro"])
            auc.append(at_argmax["roc_auc"])
            rows.append({"groups": [CONCEPT_NAMES[g] for g in subset], "m": size,
                         "f1_macro_argmax": at_argmax["f1_macro"], "f1_macro_threshold": at_threshold["f1_macro"],
                         "roc_auc": at_argmax["roc_auc"]})
        curve.append({"m": size, "num_subsets": len(f1_argmax), "f1_macro_argmax": float(np.mean(f1_argmax)),
                      "f1_macro_threshold": float(np.mean(f1_threshold)), "roc_auc": float(np.mean(auc))})
    early = curve[1:4]
    concepts_record = {"true": {c: concepts_np[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                       "pred": {c: concept_pred[:, i] for i, c in enumerate(CONCEPT_NAMES)},
                       "probabilities": {c: merged["concept_probabilities"][i] for i, c in enumerate(CONCEPT_NAMES)}}
    return {
        "inference": "official gradient inference (GradientInference.run_optim), batch 64 theo thứ tự validation",
        "decision_threshold": float(threshold),
        "validation_metrics_official_argmax": compute_metrics(labels, probabilities.argmax(1), scores),
        "validation_metrics": compute_metrics(labels, (scores >= threshold).astype(int), scores),
        "validation_concept_metrics": concept_metrics,
        "inference_steps": step_summary(merged),
        "intervention": {
            "procedure": "official two-round intervention: clamp logits (one-hot − 0.5)·10, reset label logits, "
                         "re-optimise with weights 0:0:3 (E_global only); k = 0 is the unintervened first round",
            "threshold_policy": "fixed at the unintervened validation threshold",
            "curve": curve,
            "f1_macro_k1_3_argmax": float(np.mean([e["f1_macro_argmax"] for e in early])),
            "f1_macro_k1_3_threshold": float(np.mean([e["f1_macro_threshold"] for e in early])),
            "f1_macro_k7_argmax": curve[-1]["f1_macro_argmax"],
            "f1_macro_k7_threshold": curve[-1]["f1_macro_threshold"],
            "steps": {"min": int(min(intervention_steps)), "max": int(max(intervention_steps)),
                      "mean": float(np.mean(intervention_steps))} if intervention_steps else None,
            "subsets": rows,
        },
        "validation_predictions": runtime.sample_prediction_records(valid_df, (scores >= threshold).astype(int),
                                                                    scores, concepts_record),
    }


def run(seed=DEFAULT_SEED, manifest_path=DEFAULT_MANIFEST, epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE,
        accumulate=1, backbone=DEFAULT_BACKBONE, image_size=DEFAULT_IMAGE_SIZE, device_name="auto", num_workers=0,
        checkpoint_path=None, results_path=None, overwrite=False, save=True, evaluate_only=False,
        max_train_batches=None, max_inference_steps=MAX_INFERENCE_STEPS) -> Dict[str, Any]:
    if backbone not in BACKBONE_NAMES:
        raise ValueError(f"backbone must be one of {list(BACKBONE_NAMES)}")
    if epochs < 1 or batch_size < 1 or accumulate < 1 or batch_size % accumulate:
        raise ValueError("epochs, batch_size, accumulate must be positive and batch_size divisible by accumulate")
    image_hw = image_size_hw(image_size)
    manifest_path = os.path.abspath(manifest_path)
    schema_name = concept_schema_name(manifest_path, PROJECT_ROOT)
    configuration = configuration_name(backbone, epochs, batch_size, accumulate, image_hw, schema_name)
    default_checkpoint, default_results = default_paths(seed, configuration)
    checkpoint_path, results_path = checkpoint_path or default_checkpoint, results_path or default_results
    if not evaluate_only:
        runtime.prepare_output(checkpoint_path, overwrite)
    if save:
        runtime.prepare_output(results_path, overwrite)
    runtime.set_seed(seed)
    device = runtime.get_device(device_name)
    schema = load_concept_schema(manifest_path)   # kích hoạt số trạng thái của schema (D4a: 19) cho cả tiến trình

    micro_batch = batch_size // accumulate
    bundle = get_dataloaders(manifest_path=manifest_path, project_root=REPO_ROOT, batch_size=micro_batch,
                             num_workers=num_workers, target_size=image_hw, augment_train=True,
                             augmentation_preset=AUGMENTATION_PRESET, include_test=False)
    train_loader, valid_loader = bundle["train"], bundle["valid"]
    if len(bundle["datasets"]["train"]) != 413 or len(bundle["datasets"]["valid"]) != 203:
        raise ValueError("Train/valid split phải có đúng 413/203 mẫu")
    train_observed_states = compute_train_observed_states(bundle["datasets"]["train"].df,
                                                          bundle["datasets"]["train"].label_mapping)
    manifest_sha256 = runtime.file_sha256(manifest_path)
    config = {
        "model": "ecbm_original",
        "reference": "Xu et al., ICLR 2024",
        "author_code": AUTHOR_CODE,
        "backbone": BACKBONE_NAMES[backbone], "backbone_id": backbone, "backbone_trainable": True,
        "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT,
        "epochs": epochs, "early_stopping": None, "batch_size": batch_size, "gradient_accumulation": accumulate,
        "optimizer": "SGD", "learning_rate": LEARNING_RATE, "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY,
        "scheduler": "ReduceLROnPlateau(train loss, mode=min, factor=0.1, patience=10)",
        "train_energy_weights": list(TRAIN_WEIGHTS), "concept_perturbation": list(PERTURBATION),
        "class_weighting": "none", "concept_weighting": "none", "train_sampling": "uniform shuffle",
        "final_model": "last epoch (author README)",
        "inference": {"method": "official gradient inference", "energy_weights": list(INFERENCE_WEIGHTS),
                      "optimizer": "Adam", **INFERENCE_SETTINGS, "batch_size": INFERENCE_BATCH,
                      "stopping": "batch-mean E_class fails to improve by > delta for `patience` steps",
                      "readout": "last step", "global_concepts": "hard argmax", "max_steps_guard": max_inference_steps},
        "intervention": {"method": "official two-round", "energy_weights": list(INTERVENTION_WEIGHTS)},
        "threshold_selection": threshold_selection_name(DEFAULT_THRESHOLD_METRIC),
        "adaptations_for_derm7pt": [
            "7 categorical concept groups instead of binary concepts",
            "consistent concept-state index in the x-c and c-y branches (author code reverses it in c-y)",
            "project Derm7pt letterbox preprocessing instead of the CUB pipeline",
            "uniform shuffling (author AWA2/CelebA loaders) instead of the class-balanced CUB sampler from CBM",
        ] + ([f"gradient accumulation: {accumulate} micro-batches of {micro_batch}"] if accumulate > 1 else []),
        "augmentation_preset": AUGMENTATION_PRESET, "target_size": image_size_config(image_hw),
        "concept_schema_name": schema_name, "seed": seed, "device": str(device),
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "platform": platform.platform(),
    }

    history: List[Dict[str, Any]] = []
    if evaluate_only:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["config"]["backbone_id"] != backbone:
            raise ValueError("Checkpoint backbone differs from --backbone")
        model = build_model(backbone, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        config, history = checkpoint["config"], checkpoint.get("history", [])
    else:
        model = build_model(backbone, pretrained=True).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=10)
        print(f"ECBM gốc | {BACKBONE_NAMES[backbone]} | ảnh {image_hw[0]}x{image_hw[1]} | batch {batch_size}"
              f" ({accumulate} x {micro_batch}) | {epochs} epoch | seed {seed} | {device}")
        for epoch in range(1, epochs + 1):
            started = time.monotonic()
            learning_rate = float(optimizer.param_groups[0]["lr"])
            losses = train_one_epoch(model, train_loader, optimizer, device, accumulate, max_train_batches)
            scheduler.step(losses["total"])
            val_loss = validation_loss(model, valid_loader, device)
            history.append({"epoch": epoch, "learning_rate": learning_rate, "train_loss": losses,
                            "validation_loss": val_loss, "seconds": time.monotonic() - started})
            print(f"Epoch [{epoch:03d}/{epochs:03d}] lr {learning_rate:.0e} | train {losses['total']:.4f} "
                  f"(class {losses['class']:.4f}, concept {losses['concept']:.4f}, global {losses['global']:.4f}) "
                  f"| val loss {val_loss:.4f} | {history[-1]['seconds']:.0f}s", flush=True)
        torch.save({"epoch": epochs, "model_state_dict": model.state_dict(), "config": config, "history": history,
                    "manifest_sha256": manifest_sha256, "manifest_fingerprint": manifest_fingerprint(manifest_path),
                    "concept_schema": schema}, checkpoint_path)

    started = time.monotonic()
    evaluation = evaluate(model, valid_loader, bundle["datasets"]["valid"].df, train_observed_states, device,
                          max_steps=max_inference_steps)
    official, selected = evaluation["validation_metrics_official_argmax"], evaluation["validation_metrics"]
    concepts, intervention = evaluation["validation_concept_metrics"], evaluation["intervention"]
    print(f"\nValidation (suy luận gradient của mã gốc, {time.monotonic() - started:.0f}s)")
    print(f"  argmax như mã gốc   : Macro F1 {official['f1_macro']:.4f} | Acc {official['accuracy']:.4f} "
          f"| AUC {official['roc_auc']:.4f}")
    print(f"  ngưỡng {evaluation['decision_threshold']:.4f} (val) : Macro F1 {selected['f1_macro']:.4f} "
          f"| Acc {selected['accuracy']:.4f}")
    print(f"  concept: accuracy {concepts['overall_concept_accuracy']:.4f} | Macro F1 "
          f"{concepts['overall_f1_macro_all_defined']:.4f} | đúng cả 7 {concepts['exact_match_accuracy']:.4f}")
    print(f"  can thiệp: F1 sửa 1–3 nhóm {intervention['f1_macro_k1_3_threshold']:.4f} (ngưỡng val), "
          f"{intervention['f1_macro_k1_3_argmax']:.4f} (argmax) | sửa đủ 7 {intervention['f1_macro_k7_threshold']:.4f}")
    print(f"  số bước suy luận: {evaluation['inference_steps']}")
    results = {"model": "ecbm_original", "mode": "train_validation", "configuration": configuration,
               "hyperparameters": config, "history": history, "checkpoint_path": os.path.abspath(checkpoint_path),
               "checkpoint_sha256": runtime.file_sha256(checkpoint_path), "manifest_sha256": manifest_sha256,
               "manifest_fingerprint": manifest_fingerprint(manifest_path), "concept_schema": schema,
               "train_observed_states": train_observed_states, "test_evaluated": False, **evaluation}
    if save:
        runtime.save_json(results_path, results)
        print(f"Kết quả lưu tại: {results_path}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="ECBM bám mã gốc xmed-lab/ECBM làm baseline trên Derm7pt "
                                                 "(train → validation, không chấm test)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--backbone", choices=list(BACKBONE_NAMES), default=DEFAULT_BACKBONE,
                        help="resnet101 như mã gốc (mặc định); efficientnet_b0 để so cùng backbone với baseline nội bộ")
    parser.add_argument("--image_size", default=str(DEFAULT_IMAGE_SIZE), help="Mã gốc 299; N hoặc CAOxRỘNG")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--accumulate", type=int, default=1,
                        help="Chia batch thành N lần cộng dồn gradient khi thiếu bộ nhớ (vd. 4 = 4 x 16)")
    parser.add_argument("--manifest_path", default=DEFAULT_MANIFEST, help="Mặc định schema D4a")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--results_path")
    parser.add_argument("--evaluate_only", action="store_true", help="Nạp checkpoint đã train, chỉ đánh giá lại")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--max_train_batches", type=int, help=argparse.SUPPRESS)      # chỉ để chạy thử
    parser.add_argument("--max_inference_steps", type=int, default=MAX_INFERENCE_STEPS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    return run(seed=args.seed, manifest_path=args.manifest_path, epochs=args.epochs, batch_size=args.batch_size,
               accumulate=args.accumulate, backbone=args.backbone, image_size=args.image_size,
               device_name=args.device, num_workers=args.num_workers, checkpoint_path=args.checkpoint_path,
               results_path=args.results_path, overwrite=args.overwrite, save=not args.no_save,
               evaluate_only=args.evaluate_only, max_train_batches=args.max_train_batches,
               max_inference_steps=args.max_inference_steps)


if __name__ == "__main__":
    main()
