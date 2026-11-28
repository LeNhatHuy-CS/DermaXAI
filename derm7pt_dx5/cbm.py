#!/usr/bin/env python
"""Derm7pt 5 lớp: Joint CBM (Koh et al., 2020), bản chạy trên máy (CUDA / MPS / CPU).

Cùng code với notebook Kaggle `derm7pt_dx5/notebooks/derm7pt_dx5_cbm.ipynb`: dữ liệu, backbone, chỉ số, mô hình, train, chấm điểm và
run_seed giống hệt. Chỉ khác phần cấu hình (tham số dòng lệnh, đường dẫn trên máy) và vòng lặp seed (một thiết bị,
không chia hai GPU như trên Kaggle). Chỉ dùng validation (203 ảnh); tập test không được đọc.

Ví dụ (chạy từ thư mục repo):
    .venv/bin/python derm7pt_dx5/cbm.py --backbone efficientnet_b3 --init isic --image-size 299
    .venv/bin/python derm7pt_dx5/cbm.py --backbone resnet50 --init imagenet --image-size 299 --device mps
Kết quả: <--results-dir>/derm7pt_dx5/<nhóm>/seed<seed>_e100_acc8/validation.json và checkpoint được chọn.
"""


# ==================== 1. Cấu hình (bản máy) ====================
import argparse
import os
from pathlib import Path

MODEL = "cbm"   # script này chỉ train mô hình này
REPO = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(
    description="Derm7pt 5 lớp, Joint CBM (Koh et al., 2020): bản chạy trên máy (CUDA / MPS / CPU), cùng code với notebook Kaggle "
                "derm7pt_dx5/notebooks/derm7pt_dx5_cbm.ipynb. Chỉ dùng validation; tập test không được đọc.")
parser.add_argument("--backbone", default="efficientnet_b3",
                    choices=["efficientnet_b0", "efficientnet_b3", "resnet50", "vit_b16"])
parser.add_argument("--init", default="isic", choices=["imagenet", "isic"],
                    help="isic: EfficientNet-B3 fine-tune trên ISIC 2019 (chỉ có cho efficientnet_b3)")
parser.add_argument("--image-size", type=int, default=512, choices=[299, 512],
                    help="resize cả ảnh về vuông; validation thấy trọn ảnh")
parser.add_argument("--seeds", default="42,123,2026")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--accumulate", type=int, default=8, help="mỗi batch 64 ảnh chia thành bấy nhiêu micro-batch")
parser.add_argument("--checkpoint-rule", default="best_f1", choices=["best_f1", "author"],
                    help="best_f1: epoch có Macro F1 validation cao nhất (cả 4 mô hình); author: như mã gốc "
                         "(Black-box / CBM: accuracy validation cao nhất; ECBM / GA-ECBM: epoch cuối)")
parser.add_argument("--data-root", default=str(REPO / "Derm7pt"), help="thư mục chứa Derm7pt release_v0")
parser.add_argument("--isic-weights", default=str(REPO / "weights" / "isic2019" / "best.pth"),
                    help="best.pth của EfficientNet-B3 fine-tune ISIC 2019 (kiểm tra bằng sha256)")
parser.add_argument("--results-dir", default=str(REPO / "derm7pt_dx5" / "runs"))
parser.add_argument("--device", default="auto", help="auto (cuda -> mps -> cpu) | cuda | cuda:1 | mps | cpu")
parser.add_argument("--num-workers", type=int, default=None,
                    help="số tiến trình đọc ảnh; mặc định 4 với CUDA, 0 với MPS / CPU (macOS dùng spawn: mỗi worker "
                         "chạy lại phần đầu script)")
parser.add_argument("--max-train-batches", type=int, default=None, help="chỉ để chạy thử: số batch mỗi epoch")
parser.add_argument("--evaluate-checkpoint", default=None,
                    help="chỉ chấm lại một checkpoint có sẵn (không train), ghi evaluate_only.json")
args = parser.parse_args()

# Cùng tên biến với ô cấu hình của notebook Kaggle: các phần code bên dưới giống hệt notebook.
BACKBONE = args.backbone
INIT = args.init
IMAGE_SIZE = args.image_size
SEEDS = [int(s) for s in args.seeds.split(",")]
EPOCHS = args.epochs
ACCUMULATE = args.accumulate
CHECKPOINT_RULE = args.checkpoint_rule
VARIANT = MODEL
DATA_ROOT = args.data_root
RESULTS_DIR = args.results_dir
DEVICE = args.device
MAX_TRAIN_BATCHES = args.max_train_batches
EVALUATE_CHECKPOINT = args.evaluate_checkpoint
if INIT == "isic":
    os.environ["ISIC_WEIGHTS"] = args.isic_weights   # find_isic_checkpoint() đọc biến này

# Thuật toán tất định của cuBLAS: phải đặt trước khi CUDA khởi tạo. MPS: op chưa hỗ trợ thì chạy trên CPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402  (sau khi đặt biến môi trường)

_uses_cuda = DEVICE.startswith("cuda") or (DEVICE == "auto" and torch.cuda.is_available())
NUM_WORKERS = args.num_workers if args.num_workers is not None else (4 if _uses_cuda else 0)

assert INIT == "imagenet" or BACKBONE == "efficientnet_b3", "Chỉ có checkpoint ISIC 2019 cho EfficientNet-B3"
assert ACCUMULATE >= 1 and 64 % ACCUMULATE == 0, "ACCUMULATE phải chia hết 64"

# Tên nhóm kết quả, giống notebook: ví dụ ecbm_efficientnet_b3_isic_512_bestf1_paper
RUN_GROUP = (f"{VARIANT}_{BACKBONE}{'_isic' if INIT == 'isic' else ''}_{'512' if IMAGE_SIZE == 512 else '299r'}"
             f"{'_bestf1' if CHECKPOINT_RULE == 'best_f1' else ''}_paper")
print("Cấu hình:", RUN_GROUP, "| seed", SEEDS, "| epoch", EPOCHS, "| accumulate", ACCUMULATE,
      f"(micro-batch {64 // ACCUMULATE}) | checkpoint", CHECKPOINT_RULE, "| thiết bị", DEVICE, "| workers", NUM_WORKERS)


# ==================== 2. Thư viện (giống notebook) ====================
import copy
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score,
                             roc_auc_score)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| GPU:",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có")


# ==================== 3. Dữ liệu Derm7pt (giống notebook) ====================
# 7 nhóm concept của thang 7 điểm và trạng thái của từng nhóm (thứ tự = chỉ số trạng thái), tổng 28 trạng thái.
CONCEPT_STATES = {
    "pigment_network": ["absent", "atypical", "typical"],
    "streaks": ["absent", "irregular", "regular"],
    "pigmentation": ["absent", "diffuse irregular", "diffuse regular", "localized irregular", "localized regular"],
    "regression_structures": ["absent", "blue areas", "combinations", "white areas"],
    "dots_and_globules": ["absent", "irregular", "regular"],
    "blue_whitish_veil": ["absent", "present"],
    "vascular_structures": ["absent", "arborizing", "comma", "dotted", "hairpin", "linear irregular",
                            "within regression", "wreath"],
}
CONCEPT_NAMES = list(CONCEPT_STATES)
STATE_COUNTS = [len(CONCEPT_STATES[name]) for name in CONCEPT_NAMES]   # [3, 3, 5, 4, 3, 2, 8]

# 5 lớp chẩn đoán theo Derm7PtDatasetGroupInfrequent của tác giả Derm7pt (github.com/jeremykawahara/derm7pt).
DX5_CLASSES = ("BCC", "NEV", "MEL", "MISC", "SK")
DX5_GROUPS = {
    "BCC": ("basal cell carcinoma",),
    "NEV": ("nevus", "blue nevus", "clark nevus", "combined nevus", "congenital nevus", "dermal nevus",
            "recurrent nevus", "reed or spitz nevus"),
    "MEL": ("melanoma", "melanoma (in situ)", "melanoma (less than 0.76 mm)", "melanoma (0.76 to 1.5 mm)",
            "melanoma (more than 1.5 mm)", "melanoma metastasis"),
    "MISC": ("dermatofibroma", "lentigo", "melanosis", "miscellaneous", "vascular lesion"),
    "SK": ("seborrheic keratosis",),
}
DX5_INDEX = {diagnosis: index for index, label in enumerate(DX5_CLASSES) for diagnosis in DX5_GROUPS[label]}
MEL = DX5_CLASSES.index("MEL")
NUM_CLASSES = len(DX5_CLASSES)

# sha256 của file meta trong Derm7pt release_v0: bảo đảm dùng đúng bản dữ liệu và đúng cách chia train / valid.
META_SHA256 = {
    "meta.csv": "471199fb86bcc97cd1521bcc4255bb3f9c563e2ed0ad3ff836392d81a3ed9d3b",
    "train_indexes.csv": "09b90fbb1e1244b182701fc5903742d3f09a556b9e56e085d2b56f812828abb3",
    "valid_indexes.csv": "faf999df0f6a5db24f0bbb02aa6716cab29030f934e32ece68c667e976b19608",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_release_v0(root):
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        if Path(dirpath).name == "release_v0" and {"images", "meta"} <= set(dirnames):
            return Path(dirpath)
    raise FileNotFoundError(f"Không tìm thấy Derm7pt release_v0 (có images/ và meta/) trong {root}")


RELEASE = find_release_v0(DATA_ROOT)
for name, digest in META_SHA256.items():
    assert sha256(RELEASE / "meta" / name) == digest, f"{name} khác bản Derm7pt đã dùng cho các run trước"

meta = pd.read_csv(RELEASE / "meta" / "meta.csv")
meta["source_index"] = meta.index
meta["split"] = None
for split in ("train", "valid"):            # tập test không được đọc trong notebook này
    meta.loc[pd.read_csv(RELEASE / "meta" / f"{split}_indexes.csv")["indexes"], "split"] = split
data = meta[meta["split"].notna()].copy()

# Bản Derm7pt trên Kaggle viết hoa/thường khác meta.csv ở vài thư mục (vd. FCl/ và FCL/): tra đường dẫn không phân biệt.
image_files = {}
for dirpath, _, filenames in os.walk(RELEASE / "images", followlinks=True):
    for filename in filenames:
        path = Path(dirpath) / filename
        image_files.setdefault(str(path.relative_to(RELEASE)).lower(), path)
data["image_path"] = [image_files.get(f"images/{derm}".lower()) for derm in data["derm"]]
assert data["image_path"].notna().all(), data.loc[data["image_path"].isna(), "derm"].tolist()[:5]

data["label"] = data["diagnosis"].map(DX5_INDEX)
assert data["label"].notna().all(), sorted(data.loc[data["label"].isna(), "diagnosis"].unique())
data["label"] = data["label"].astype(int)
for name in CONCEPT_NAMES:
    assert data[name].isin(CONCEPT_STATES[name]).all(), name

train_table = data[data["split"] == "train"].reset_index(drop=True)
valid_table = data[data["split"] == "valid"].reset_index(drop=True)
assert np.bincount(train_table["label"], minlength=NUM_CLASSES).tolist() == [19, 256, 90, 32, 16]
assert np.bincount(valid_table["label"], minlength=NUM_CLASSES).tolist() == [7, 100, 61, 25, 10]

# Trạng thái concept có mặt trong train: dùng cho Macro F1 "train-observed" của concept.
TRAIN_OBSERVED_STATES = {name: sorted({CONCEPT_STATES[name].index(v) for v in train_table[name].unique()})
                         for name in CONCEPT_NAMES}
print("Derm7pt:", RELEASE)
for table in (train_table, valid_table):
    counts = np.bincount(table["label"], minlength=NUM_CLASSES)
    print(f"  {table['split'][0]:5s} {len(table)} ảnh |", ", ".join(f"{c} {n}" for c, n in zip(DX5_CLASSES, counts)))


# ==================== 4. Dataset, tiền xử lý ảnh và DataLoader (giống notebook) ====================
class Derm7ptDataset(Dataset):
    """Một ảnh soi da, nhãn 5 lớp và chỉ số trạng thái của 7 nhóm concept."""

    def __init__(self, table, transform):
        self.table = table
        self.transform = transform
        self.labels = torch.as_tensor(table["label"].to_numpy(), dtype=torch.long)
        self.concepts = torch.as_tensor(np.stack([table[name].map(CONCEPT_STATES[name].index).to_numpy()
                                                  for name in CONCEPT_NAMES], 1), dtype=torch.long)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        image = Image.open(self.table["image_path"].iloc[index]).convert("RGB")
        return {"image": self.transform(image), "label": self.labels[index], "concept_indices": self.concepts[index]}


def image_transforms(size):
    """Resize cả ảnh (768x512 -> size x size, không cắt bỏ phần nào), rồi tăng cường CUB của tác giả ECBM / CBM."""
    normalize = transforms.Normalize(mean=[0.5] * 3, std=[2.0] * 3)        # chuẩn hoá của công thức gốc
    resize = transforms.Resize((size, size))
    train = transforms.Compose([
        resize,
        transforms.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
        transforms.RandomResizedCrop(size),                                 # chỉ để tăng cường, sau khi đã resize
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    valid = transforms.Compose([resize, transforms.ToTensor(), normalize])  # validation thấy trọn ảnh
    return train, valid


BATCH_SIZE = 64


def make_loaders():
    train_transform, valid_transform = image_transforms(IMAGE_SIZE)
    train = Derm7ptDataset(train_table, train_transform)
    valid = Derm7ptDataset(valid_table, valid_transform)
    # Như dataset.load_data của Koh et al. (không -resampling): xáo trộn thường, bỏ batch cuối thiếu.
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=NUM_WORKERS)
    valid_loader = DataLoader(valid, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    return train_loader, valid_loader


# ==================== 5. Backbone (giống notebook) ====================
FEATURE_DIM = {"efficientnet_b0": 1280, "efficientnet_b3": 1536, "resnet50": 2048, "vit_b16": 768}[BACKBONE]

# Checkpoint EfficientNet-B3 fine-tune trên ISIC 2019 (chọn theo AUC macro): kiểm tra bằng sha256.
ISIC_SHA256 = "b4bc11a37568b50300052e135e476e6def65018793e490d22717709a8c03865c"


def find_isic_checkpoint():
    if os.environ.get("ISIC_WEIGHTS"):
        candidates = [Path(os.environ["ISIC_WEIGHTS"])]
    else:
        candidates = [Path(d) / "best.pth" for d, _, files in os.walk(DATA_ROOT, followlinks=True) if "best.pth" in files]
    for path in candidates:
        if sha256(path) == ISIC_SHA256:
            return path
    raise FileNotFoundError(f"Không có best.pth nào khớp sha256 ISIC trong {candidates}")


ISIC_WEIGHTS = find_isic_checkpoint() if INIT == "isic" else None


# ViT-B/16 (timm, ImageNet-21k pretrain + ImageNet-1k fine-tune), dùng cùng ảnh 299/512 như các backbone khác:
# dynamic_img_pad đệm ảnh lên bội số 16, dynamic_img_size nội suy position embedding (14x14 -> 19x19 ở ảnh 299).
VIT_NAME = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
# Với SGD lr 0.01 không warmup, ViT phân kỳ ngay epoch đầu. Như fine-tune ViT bằng SGD trong Dosovitskiy et al. (2021),
# chỉ với ViT: clip gradient toàn cục về norm 1.0 trước mỗi bước SGD, và warmup tuyến tính 30 bước đầu (5 epoch).
# lr trong param_groups được trả lại ngay sau bước, nên lịch giảm lr của từng công thức không đổi; Adam của bước suy
# luận ECBM không bị động tới.
WARMUP_STEPS, CLIP_NORM = 30, 1.0
STABILIZER_NOTE = (f"every SGD step: global gradient-norm clipping at {CLIP_NORM} and linear lr warmup over the first "
                   f"{WARMUP_STEPS} optimizer steps (5 epochs); lr schedule otherwise unchanged")


def install_sgd_warmup_clip(warmup_steps=WARMUP_STEPS, max_norm=CLIP_NORM):
    """Bọc torch.optim.SGD.step một lần cho cả tiến trình (gọi lại nhiều lần cũng không bọc chồng)."""
    if getattr(torch.optim.SGD, "_warmup_clip_installed", False):
        return
    original_step = torch.optim.SGD.step

    def step(self, closure=None):
        params = [p for group in self.param_groups for p in group["params"] if p.grad is not None]
        torch.nn.utils.clip_grad_norm_(params, max_norm)
        done = self.__dict__.get("_warmup_steps_done", 0)
        scale = min(1.0, (done + 1) / warmup_steps)
        saved = [group["lr"] for group in self.param_groups]
        for group in self.param_groups:
            group["lr"] = group["lr"] * scale
        try:
            return original_step(self, closure)
        finally:
            for group, lr in zip(self.param_groups, saved):
                group["lr"] = lr
            self._warmup_steps_done = done + 1

    torch.optim.SGD.step = step
    torch.optim.SGD._warmup_clip_installed = True


if BACKBONE == "vit_b16":
    import timm
    install_sgd_warmup_clip()


def build_backbone(pretrained=True):
    """Phần trích đặc trưng của backbone (bỏ lớp phân loại): ảnh -> vector FEATURE_DIM sau global pooling
    (ViT: class token). pretrained=False chỉ dùng khi nạp lại một checkpoint đã train."""
    if BACKBONE == "vit_b16":
        return timm.create_model(VIT_NAME, pretrained=pretrained, num_classes=0, dynamic_img_size=True,
                                 dynamic_img_pad=True)
    if BACKBONE == "efficientnet_b0":
        network = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        return nn.Sequential(network.features, network.avgpool)
    if BACKBONE == "resnet50":
        network = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        return nn.Sequential(*list(network.children())[:-1])
    use_imagenet = pretrained and INIT == "imagenet"
    network = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1 if use_imagenet else None)
    if pretrained and INIT == "isic":
        # Lấy phần features của checkpoint ISIC, bỏ đầu phân loại 8 lớp của ISIC.
        state = torch.load(ISIC_WEIGHTS, map_location="cpu")["state_dict"]
        network.features.load_state_dict({k[len("features."):]: v for k, v in state.items() if k.startswith("features.")})
    return nn.Sequential(network.features, network.avgpool)


def init_record():
    if INIT == "imagenet":
        return {"efficientnet_b0": "ImageNet IMAGENET1K_V1", "efficientnet_b3": "ImageNet IMAGENET1K_V1",
                "resnet50": "ImageNet IMAGENET1K_V2",
                "vit_b16": "ImageNet timm augreg2_in21k_ft_in1k (ImageNet-21k pretrain, ImageNet-1k fine-tune)"}[BACKBONE]
    return {"source": "ISIC 2019 fine-tune of EfficientNet-B3", "sha256": ISIC_SHA256}


print(BACKBONE, FEATURE_DIM, "chiều | khởi tạo:", init_record())


# ==================== 6. Chỉ số đánh giá (giống notebook) ====================
def _auc(y, score):
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None


def multiclass_metrics(y_true, probabilities):
    """Chỉ số ở quyết định argmax; ROC-AUC là trung bình macro của các AUC một-lớp-với-phần-còn-lại."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    y_pred = probabilities.argmax(1)
    labels = list(range(probabilities.shape[1]))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class, aucs = {}, []
    for index, name in enumerate(DX5_CLASSES[:len(labels)]):
        truth, predicted = y_true == index, y_pred == index
        auc = _auc(truth.astype(int), probabilities[:, index])
        aucs.append(auc)
        per_class[name] = {"support": int(truth.sum()), "predicted": int(predicted.sum()),
                           "recall": float((truth & predicted).sum() / max(truth.sum(), 1)),
                           "precision": float((truth & predicted).sum() / max(predicted.sum(), 1)),
                           "f1": float(f1[index]), "roc_auc_ovr": auc}
    melanoma, called = y_true == MEL, y_pred == MEL
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(np.mean(f1)),
        "roc_auc": float(np.mean([a for a in aucs if a is not None])),
        "per_class": per_class,
        "melanoma_vs_rest": {"roc_auc": aucs[MEL], "sensitivity": per_class["MEL"]["recall"],
                             "specificity": float((~melanoma & ~called).sum() / max((~melanoma).sum(), 1)),
                             "f1": per_class["MEL"]["f1"]},
        "confusion_matrix": {"rows_true_cols_pred": list(DX5_CLASSES[:len(labels)]),
                             "counts": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
        "total_samples": int(len(y_true)),
    }


def concept_metrics(concepts_true, concepts_pred):
    """Accuracy và Macro F1 của từng nhóm concept (trên mọi trạng thái và trên trạng thái có trong train), rồi lấy
    trung bình qua 7 nhóm. concepts_true / concepts_pred: mảng [N, 7] chỉ số trạng thái."""
    per_concept = {}
    profile_correct = np.ones(len(concepts_true), dtype=bool)
    for group, name in enumerate(CONCEPT_NAMES):
        y_true, y_pred = np.asarray(concepts_true[:, group]).astype(int), np.asarray(concepts_pred[:, group]).astype(int)
        profile_correct &= y_true == y_pred
        all_labels = list(range(STATE_COUNTS[group]))
        observed = TRAIN_OBSERVED_STATES[name]
        per_concept[name] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro_all_defined": float(f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)),
            "balanced_accuracy_all_defined": float(recall_score(y_true, y_pred, labels=all_labels, average="macro",
                                                                zero_division=0)),
            "num_states_all": STATE_COUNTS[group],
            "support": np.bincount(y_true, minlength=STATE_COUNTS[group]).astype(int).tolist(),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=all_labels).astype(int).tolist(),
            "per_state_f1": f1_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0).astype(float).tolist(),
            "f1_macro_train_observed": float(f1_score(y_true, y_pred, labels=observed, average="macro", zero_division=0)),
            "balanced_accuracy_train_observed": float(recall_score(y_true, y_pred, labels=observed, average="macro",
                                                                   zero_division=0)),
            "num_states_train_observed": len(observed),
        }
    count = len(per_concept)
    return {
        "overall_concept_accuracy": float(sum(v["accuracy"] for v in per_concept.values()) / count),
        "overall_f1_macro_all_defined": float(sum(v["f1_macro_all_defined"] for v in per_concept.values()) / count),
        "exact_match_accuracy": float(profile_correct.mean()),
        "per_concept": per_concept,
        "overall_f1_macro_train_observed": float(sum(v["f1_macro_train_observed"] for v in per_concept.values()) / count),
    }


def intervention_row(labels, base_correct, probabilities, subset, extra=None):
    # Một tập nhóm được sửa, chấm ở argmax; help / harm = tỉ lệ ca sai -> đúng / đúng -> sai so với k = 0.
    metrics = multiclass_metrics(labels, probabilities)
    right = np.asarray(probabilities).argmax(1) == labels
    return {"groups": [CONCEPT_NAMES[g] for g in subset], "m": len(subset),
            "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
            "f1_macro": metrics["f1_macro"], "roc_auc": metrics["roc_auc"],
            "melanoma_auc": metrics["melanoma_vs_rest"]["roc_auc"],
            "melanoma_sensitivity": metrics["melanoma_vs_rest"]["sensitivity"],
            "help": float((~base_correct & right).mean()), "harm": float((base_correct & ~right).mean()),
            **(extra or {})}


def score_interventions(labels, base_probabilities, intervene, procedure, extra=None):
    """Chấm mọi tập con của 7 nhóm (128 tập). intervene(subset) trả về xác suất [N, 5] sau khi sửa đúng các nhóm trong
    subset; k = 0 là mô hình chưa can thiệp. Trung bình mọi tập con cùng kích thước k."""
    labels = np.asarray(labels).astype(int)
    base_correct = np.asarray(base_probabilities).argmax(1) == labels
    groups = len(CONCEPT_NAMES)
    rows, curve = [], []
    for size in range(groups + 1):
        level = []
        for subset in combinations(range(groups), size):
            probabilities = base_probabilities if size == 0 else intervene(subset)
            level.append(intervention_row(labels, base_correct, probabilities, subset,
                                          extra(subset, probabilities) if extra else None))
        rows.extend(level)
        keys = [k for k, v in level[0].items() if k not in ("groups", "m")]
        curve.append({"m": size, "num_subsets": len(level),
                      **{k: (float(np.mean([r[k] for r in level if r[k] is not None]))
                             if any(r[k] is not None for r in level) else None) for k in keys}})
    early = curve[1:4]
    summary = {f"{key}_k1_3": float(np.mean([e[key] for e in early]))
               for key in ("accuracy", "f1_macro", "roc_auc", "melanoma_auc", "help", "harm")}
    summary.update({f"{key}_k7": curve[-1][key] for key in ("accuracy", "f1_macro", "roc_auc", "melanoma_auc",
                                                             "help", "harm")})
    return {"procedure": procedure, "decision": "argmax over the five classes",
            "help_harm": "share of all validation cases turned wrong->correct / correct->wrong relative to k = 0",
            "curve": curve, **summary, "subsets": rows}


def prediction_records(table, probabilities, concept_outputs=None):
    probabilities = np.asarray(probabilities, dtype=float)
    records = []
    for index, (_, row) in enumerate(table.iterrows()):
        records.append({
            "case_num": int(row["case_num"]), "source_index": int(row["source_index"]), "split": str(row["split"]),
            "diagnosis": str(row["diagnosis"]), "y_true": int(row["label"]), "y_pred": int(probabilities[index].argmax()),
            "probabilities": probabilities[index].tolist(),
        })
        if concept_outputs is not None:
            records[-1].update({
                "concept_true": {c: int(concept_outputs["true"][c][index]) for c in CONCEPT_NAMES},
                "concept_pred": {c: int(concept_outputs["pred"][c][index]) for c in CONCEPT_NAMES},
                "concept_probabilities": {c: np.asarray(concept_outputs["probabilities"][c][index]).tolist()
                                          for c in CONCEPT_NAMES},
            })
    return records


def concept_record(concepts_np, concept_pred, probabilities):
    return {"true": {c: concepts_np[:, i] for i, c in enumerate(CONCEPT_NAMES)},
            "pred": {c: concept_pred[:, i] for i, c in enumerate(CONCEPT_NAMES)},
            "probabilities": {c: probabilities[i] for i, c in enumerate(CONCEPT_NAMES)}}


# ==================== 7. Tiện ích (giống notebook) ====================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():
    if DEVICE != "auto":
        return torch.device(DEVICE)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_dir_of(seed):
    return Path(RESULTS_DIR) / "derm7pt_dx5" / RUN_GROUP / (f"seed{seed}_e{EPOCHS}" + (f"_acc{ACCUMULATE}" if ACCUMULATE > 1 else ""))


def common_config(seed, device):
    return {"model": RUN_GROUP, "task": "dx5", "classes": list(DX5_CLASSES),
            "class_grouping": "Derm7PtDatasetGroupInfrequent (jeremykawahara/derm7pt)",
            "class_members": {label: list(names) for label, names in DX5_GROUPS.items()},
            "backbone": BACKBONE, "pretrained_weights": init_record(), "backbone_trainable": True,
            "seed": seed, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "image_size": IMAGE_SIZE,
            "image_pipeline": f"train: Resize {IMAGE_SIZE}x{IMAGE_SIZE} -> ColorJitter -> RandomResizedCrop({IMAGE_SIZE}) "
                              f"-> HFlip; valid: Resize {IMAGE_SIZE}x{IMAGE_SIZE} only; normalize mean 0.5 / std 2",
            "gradient_accumulation": ACCUMULATE,
            "accumulation_note": "same batches and gradient as batch 64; BatchNorm statistics over the micro-batches",
            **({"backbone_model": VIT_NAME, "optimizer_stabilizer": STABILIZER_NOTE} if BACKBONE == "vit_b16" else {}),
            "data_sha256": META_SHA256, "device": str(device), "deterministic_algorithms": "warn_only",
            "max_train_batches": MAX_TRAIN_BATCHES, "source": "self-contained notebook"}


@contextmanager
def preserved_rng():
    # Lượt chấm validation thêm ở mỗi epoch (để chọn checkpoint) không được ăn vào dãy số ngẫu nhiên của lượt train:
    # mỗi lần lặp DataLoader rút một base seed từ RNG chung. Lưu rồi trả lại trạng thái RNG.
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if states[3] is not None:
            torch.cuda.set_rng_state_all(states[3])


def checkpoint_note(author_rule):
    return ("best validation Macro F1 (argmax decision; first epoch reaching the maximum). The same validation split "
            "is used for reporting, so validation numbers are optimistic for every model alike"
            if CHECKPOINT_RULE == "best_f1" else author_rule)


def save_checkpoint(path, **payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def save_result(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
    print("Đã lưu", path, flush=True)


# ==================== 8. Mô hình (giống notebook) ====================
# Siêu tham số của yewsiang/ConceptBottleneck (commit d6353f2), README "3. Joint" (Joint0.01Model)
LEARNING_RATE, MOMENTUM, WEIGHT_DECAY = 1e-3, 0.9, 4e-4
ATTR_LOSS_WEIGHT = 0.01                  # λ
SCHEDULER_STEP, LR_DECAY = 1000, 0.1     # StepLR(step 1000): với 100 epoch lr không giảm
DROPOUT = 0.5                            # F.dropout mặc định trong Inception3.forward
INIT_STD = 0.1                           # khởi tạo Inception3: truncnorm(-2, 2, scale=0.1) cho mọi Linear
GROUP_SLICES = [slice(int(sum(STATE_COUNTS[:g])), int(sum(STATE_COUNTS[:g + 1]))) for g in range(len(STATE_COUNTS))]
N_ATTRIBUTES = sum(STATE_COUNTS)         # 28 trạng thái concept = 28 thuộc tính nhị phân (one-hot trong mỗi nhóm)


class JointCBM(nn.Module):
    """ModelXtoCtoY: đặc trưng backbone -> dropout 0.5 -> một FC(features, 1) cho mỗi thuộc tính -> logits thuộc tính đi
    thẳng vào đầu chẩn đoán Linear(28, 5) (không ReLU / sigmoid). 28 FC được gộp thành một Linear(features, 28)."""

    def __init__(self, backbone, in_features, n_attributes=N_ATTRIBUTES, num_classes=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.features = backbone
        self.dropout = dropout
        self.attribute_fc = nn.Linear(in_features, n_attributes)
        with torch.no_grad():
            nn.init.trunc_normal_(self.attribute_fc.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD)
        self.class_fc = nn.Linear(n_attributes, num_classes)   # MLP(expand_dim=0): khởi tạo mặc định của PyTorch

    def attribute_logits(self, images):
        features = torch.flatten(self.features(images), 1)
        return self.attribute_fc(F.dropout(features, p=self.dropout, training=self.training))

    def bottleneck(self, attribute_logits):
        return attribute_logits                                 # End2EndModel.forward_stage2: logits thô

    def forward(self, images):
        logits = self.attribute_logits(images)
        return self.class_fc(self.bottleneck(logits)), logits


def build_model(pretrained=True):
    return JointCBM(build_backbone(pretrained), FEATURE_DIM)


def attribute_targets(concept_indices):
    # Chỉ số trạng thái [B, 7] -> 28 nhãn thuộc tính nhị phân (one-hot trong mỗi nhóm).
    return torch.cat([F.one_hot(concept_indices[:, g], count) for g, count in enumerate(STATE_COUNTS)], 1).float()


def imbalance_weights(train_concept_indices):
    # dataset.find_class_imbalance(multiple_attr=True): n / n_pos − 1 cho mỗi thuộc tính; 0 nếu train không có ca dương.
    positives = attribute_targets(train_concept_indices).sum(0)
    weights = len(train_concept_indices) / positives.clamp_min(1) - 1
    return torch.where(positives > 0, weights, torch.zeros_like(weights))


def joint_loss(class_logits, attribute_logits, labels, attributes, attribute_weights, attr_loss_weight=ATTR_LOSS_WEIGHT):
    # train.py run_epoch (end2end): [CE(y)] + [λ·BCEWithLogits(weight=w_i)(c_i)], tổng chia 1 + λ·n_attributes.
    class_loss = F.cross_entropy(class_logits, labels)
    per_attribute = F.binary_cross_entropy_with_logits(attribute_logits, attributes, reduction="none").mean(0)
    concept_loss = (attribute_weights * per_attribute).sum()
    total = (class_loss + attr_loss_weight * concept_loss) / (1 + attr_loss_weight * attribute_logits.shape[1])
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite CBM training loss")
    return total, {"class": float(class_loss.detach()), "concept": float(concept_loss.detach())}


# ==================== 9. Loss và một epoch train (giống notebook) ====================
def train_one_epoch(model, loader, optimizer, device, attribute_weights, accumulate=1, max_batches=None):
    # Một bước SGD cho mỗi batch 64; mọi số hạng loss là trung bình theo batch nên cộng dồn micro-batch cho đúng
    # gradient batch 64 (BatchNorm tính trên micro-batch).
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
            loss, parts = joint_loss(class_logits, attribute_logits, labels[part], attributes[part], weights)
            (loss * len(labels[part]) / len(labels)).backward()
            correct += int((class_logits.argmax(1) == labels[part]).sum())
            for name, value in {"total": float(loss.detach()), **parts}.items():
                totals[name] = totals.get(name, 0.0) + value * len(labels[part])
        optimizer.step()
        seen += len(labels)
    return {**{name: value / seen for name, value in totals.items()}, "accuracy": correct / seen}


@torch.no_grad()
def validate(model, loader, device, attribute_weights):
    # Lượt validation của train.py: cùng loss, chế độ eval. Thêm Macro F1 / AUC chẩn đoán; chỉ số dùng để chọn
    # checkpoint theo CHECKPOINT_RULE (best_f1: Macro F1; author: accuracy như mã gốc).
    model.eval()
    total, seen, correct = 0.0, 0, 0
    weights = attribute_weights.to(device)
    all_logits, all_labels = [], []
    for batch in loader:
        labels = batch["label"].to(device)
        class_logits, attribute_logits = model(batch["image"].to(device))
        loss, _ = joint_loss(class_logits, attribute_logits, labels, attribute_targets(batch["concept_indices"]).to(device),
                             weights)
        total += float(loss) * len(labels)
        correct += int((class_logits.argmax(1) == labels).sum())
        seen += len(labels)
        all_logits.append(class_logits.cpu())
        all_labels.append(batch["label"])
    metrics = multiclass_metrics(torch.cat(all_labels).numpy(), torch.cat(all_logits).softmax(1).double().numpy())
    return {"loss": total / seen, "accuracy": correct / seen, "f1_macro": metrics["f1_macro"],
            "roc_auc": metrics["roc_auc"]}


# ==================== 10. Chấm validation (giống notebook) ====================
@torch.no_grad()
def predict_attributes(model, loader, device):
    model.eval()
    logits, labels, concepts = [], [], []
    for batch in loader:
        logits.append(model.attribute_logits(batch["image"].to(device)).cpu())
        labels.append(batch["label"])
        concepts.append(batch["concept_indices"])
    return torch.cat(logits), torch.cat(labels), torch.cat(concepts)


def replacement_values(attribute_logits):
    # tti.py: phân vị 5 / 95 của logit dự đoán từng thuộc tính trên tập được chấm.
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
def evaluate(model, valid_loader, device):
    # Concept đọc bằng argmax logit thuộc tính trong mỗi nhóm. Can thiệp (tti.py, mô hình joint): nhóm được sửa gán
    # phân vị 95 (trạng thái đúng) / 5 (trạng thái khác), chạy lại đầu chẩn đoán; trung bình mọi tập con cùng kích thước.
    attribute_logits, labels, concepts_true = predict_attributes(model, valid_loader, device)
    head = model.class_fc.cpu().eval()
    stage2_inputs = model.bottleneck(attribute_logits)
    probabilities = head(stage2_inputs).softmax(1).double().numpy()
    labels_np = labels.numpy()
    attributes_true = attribute_targets(concepts_true)
    attribute_accuracy = float(((attribute_logits.sigmoid() >= 0.5).float() == attributes_true).float().mean())
    concept_pred = np.stack([attribute_logits[:, part].argmax(1).numpy() for part in GROUP_SLICES], 1)
    concepts_np = concepts_true.numpy()
    concepts = concept_metrics(concepts_np, concept_pred)
    concepts["binary_attribute_accuracy"] = attribute_accuracy
    low, high = replacement_values(attribute_logits)
    intervention = score_interventions(
        labels_np, probabilities,
        lambda subset: head(intervene(stage2_inputs, attributes_true, subset, low, high)).softmax(1).double().numpy(),
        "tti.py joint model: intervened groups set to the 95th (true state) / 5th (other states) percentile of the "
        "attribute logits on the validation split; task head rerun; all subsets of each size averaged")
    intervention.update({"replacement_low": low.tolist(), "replacement_high": high.tolist()})
    group_probabilities = [attribute_logits[:, part].sigmoid().numpy() for part in GROUP_SLICES]
    return {
        "validation_metrics": multiclass_metrics(labels_np, probabilities),
        "validation_concept_metrics": concepts,
        "concept_readout": "argmax of the attribute logits inside each group; per-state values are sigmoids",
        "intervention": intervention,
        "validation_predictions": prediction_records(valid_table, probabilities,
                                                     concept_record(concepts_np, concept_pred, group_probabilities)),
    }


# ==================== 11. Train một seed (giống notebook) ====================
RECIPE = {
    "author_code": {"repo": "https://github.com/yewsiang/ConceptBottleneck",
                    "commit": "d6353f270702b92feb5b084a6fd065f891d583f8", "recipe": "README 3. Joint (Joint0.01Model)"},
    "variant": "Joint", "dropout": DROPOUT, "attribute_init": f"truncated normal std {INIT_STD} (±2 std)",
    "task_head": f"Linear(28, {NUM_CLASSES})", "bottleneck": "logits", "optimizer": "SGD",
    "learning_rate": LEARNING_RATE, "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY,
    "scheduler": f"StepLR(step_size={SCHEDULER_STEP}, gamma={LR_DECAY})", "attr_loss_weight": ATTR_LOSS_WEIGHT,
    "normalize_loss": f"divide by 1 + {ATTR_LOSS_WEIGHT}·{N_ATTRIBUTES}", "class_weights": False,
    "train_sampler": "shuffle", "train_drop_last": True,
    "checkpoint_selection": checkpoint_note("best validation task accuracy (argmax)"), "concept_states": N_ATTRIBUTES,
}


def run_seed(seed):
    run_dir = run_dir_of(seed)
    results_path, checkpoint_path = run_dir / "validation.json", run_dir / "best.pth"
    if results_path.exists():
        print(f"seed {seed}: đã có {results_path}, bỏ qua")
        return
    set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = get_device()
    train_loader, valid_loader = make_loaders()
    attribute_weights = imbalance_weights(train_loader.dataset.concepts)
    config = {**common_config(seed, device), **RECIPE,
              "attribute_loss_weights": {"rule": "n / n_pos − 1 on the training split, 0 without positives",
                                         "values": attribute_weights.tolist()}}
    model = build_model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=SCHEDULER_STEP, gamma=LR_DECAY)
    run_dir.mkdir(parents=True, exist_ok=True)
    select_by = "f1_macro" if CHECKPOINT_RULE == "best_f1" else "accuracy"
    history, best_score, best_epoch, started_run = [], -1.0, -1, time.time()
    print(f"{RUN_GROUP} | seed {seed} | {device} | {run_dir}", flush=True)
    for epoch in range(EPOCHS):                                 # train.py đếm epoch từ 0
        started = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        train_stats = train_one_epoch(model, train_loader, optimizer, device, attribute_weights, ACCUMULATE,
                                      max_batches=MAX_TRAIN_BATCHES)
        val_stats = validate(model, valid_loader, device, attribute_weights)
        improved = best_score < val_stats[select_by]
        if improved:
            best_score, best_epoch = val_stats[select_by], epoch
        history.append({"epoch": epoch, "lr": lr, "train": train_stats, "validation": val_stats,
                        "best": improved, "seconds": time.monotonic() - started})
        if improved:
            save_checkpoint(checkpoint_path, epoch=epoch, model_state_dict=model.state_dict(), config=config,
                            history=history)
        scheduler.step()
        if (epoch + 1) % 10 == 0 or epoch in (0, EPOCHS - 1):
            print(f"  epoch {epoch:3d}/{EPOCHS - 1} | lr {lr:.0e} | train loss {train_stats['total']:.4f} | "
                  f"val acc {val_stats['accuracy']:.3f} F1 {val_stats['f1_macro']:.3f} "
                  f"(tốt nhất {select_by} {best_score:.3f} ở epoch {best_epoch}) | "
                  f"{history[-1]['seconds']:.0f}s/epoch", flush=True)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model_state_dict"])
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"  chấm validation ở epoch tốt nhất {best_epoch} và 128 tập con concept...", flush=True)
    evaluation = evaluate(model.to(device), valid_loader, device)
    result = {"model": RUN_GROUP, "hyperparameters": config, "history": history, "best_epoch": best_epoch,
              "selected_epoch": best_epoch,
              "selection": {"rule": CHECKPOINT_RULE, "metric": select_by, "value_at_selected_epoch": best_score,
                            "last_epoch_validation": history[-1]["validation"]},
              "checkpoint_path": str(checkpoint_path.resolve()), "checkpoint_sha256": sha256(checkpoint_path),
              "test_evaluated": False, **evaluation}
    save_result(results_path, result)
    m = evaluation["validation_metrics"]
    print(f"seed {seed} xong sau {(time.time() - started_run) / 60:.0f} phút | Macro F1 {m['f1_macro']:.4f} | "
          f"AUC {m['roc_auc']:.4f} | concept F1 {evaluation['validation_concept_metrics']['overall_f1_macro_all_defined']:.4f}"
          f" | sửa 1–3 nhóm: acc {evaluation['intervention']['accuracy_k1_3']:.4f}, "
          f"gây hại {evaluation['intervention']['harm_k1_3']:.2%}", flush=True)


def evaluate_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, valid_loader = make_loaders()
    device = get_device()
    return evaluate(model.to(device), valid_loader, device)


# === Chạy các seed (trên máy: lần lượt trên một thiết bị) ===
# Muốn chạy song song trên nhiều GPU: mở nhiều tiến trình, mỗi tiến trình một --device cuda:i và một phần --seeds.
if __name__ == "__main__":
    if EVALUATE_CHECKPOINT:
        evaluation = evaluate_checkpoint(Path(EVALUATE_CHECKPOINT))
        Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
        save_result(Path(RESULTS_DIR) / "evaluate_only.json", evaluation)
        sys.exit(0)
    for seed in SEEDS:
        run_seed(seed)

    # === Tóm tắt ===
    def mean_sd(values):
        values = [v for v in values if v is not None]
        if not values:
            return "-"
        return f"{np.mean(values):.4f} ± {np.std(values, ddof=1) if len(values) > 1 else 0:.4f}"


    runs = {seed: json.loads((run_dir_of(seed) / "validation.json").read_text())
            for seed in SEEDS if (run_dir_of(seed) / "validation.json").exists()}
    print(RUN_GROUP, "| validation 203 ảnh | seed:", list(runs))
    rows = [("Accuracy", lambda r: r["validation_metrics"]["accuracy"]),
            ("Balanced accuracy", lambda r: r["validation_metrics"]["balanced_accuracy"]),
            ("Macro F1", lambda r: r["validation_metrics"]["f1_macro"]),
            ("ROC-AUC macro", lambda r: r["validation_metrics"]["roc_auc"]),
            ("MEL AUC", lambda r: r["validation_metrics"]["melanoma_vs_rest"]["roc_auc"]),
            ("Epoch được chọn", lambda r: r.get("selected_epoch"))]
    rows += [("Concept accuracy", lambda r: r["validation_concept_metrics"]["overall_concept_accuracy"]),
             ("Concept Macro F1", lambda r: r["validation_concept_metrics"]["overall_f1_macro_all_defined"]),
             ("Accuracy khi sửa 1–3 nhóm", lambda r: r["intervention"]["accuracy_k1_3"]),
             ("Gây hại khi sửa 1–3 nhóm", lambda r: r["intervention"]["harm_k1_3"]),
             ("Giúp khi sửa 1–3 nhóm", lambda r: r["intervention"]["help_k1_3"]),
             ("Accuracy khi sửa cả 7 nhóm", lambda r: r["intervention"]["accuracy_k7"])]
    for label, read in rows:
        values = [read(r) for r in runs.values()]
        print(f"  {label:32s} {mean_sd(values):>18s}   từng seed: {[round(v, 4) for v in values if v is not None]}")
