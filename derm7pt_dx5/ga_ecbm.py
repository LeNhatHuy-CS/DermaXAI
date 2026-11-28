#!/usr/bin/env python
"""Derm7pt 5 lớp: GA-ECBM (Gated Additive ECBM), bản chạy trên máy (CUDA / MPS / CPU).

Cùng code với notebook Kaggle `derm7pt_dx5/notebooks/derm7pt_dx5_ga_ecbm.ipynb`: dữ liệu, backbone, chỉ số, mô hình, train, chấm điểm và
run_seed giống hệt. Chỉ khác phần cấu hình (tham số dòng lệnh, đường dẫn trên máy) và vòng lặp seed (một thiết bị,
không chia hai GPU như trên Kaggle). Chỉ dùng validation (203 ảnh); tập test không được đọc.

Ví dụ (chạy từ thư mục repo):
    .venv/bin/python derm7pt_dx5/ga_ecbm.py --backbone efficientnet_b3 --init isic --image-size 299
    .venv/bin/python derm7pt_dx5/ga_ecbm.py --backbone resnet50 --init imagenet --image-size 299 --device mps
Kết quả: <--results-dir>/derm7pt_dx5/<nhóm>/seed<seed>_e100_acc8/validation.json và checkpoint được chọn.
"""


# ==================== 1. Cấu hình (bản máy) ====================
import argparse
import os
from pathlib import Path

MODEL = "ga_ecbm"   # script này chỉ train mô hình này
REPO = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(
    description="Derm7pt 5 lớp, GA-ECBM (Gated Additive ECBM): bản chạy trên máy (CUDA / MPS / CPU), cùng code với notebook Kaggle "
                "derm7pt_dx5/notebooks/derm7pt_dx5_ga_ecbm.ipynb. Chỉ dùng validation; tập test không được đọc.")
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
parser.add_argument("--stop-gradient", action="store_true",
                    help="cải tiến #1 (đã KHÔNG ĐẠT): ba loss thêm không cập nhật backbone / E_class")
parser.add_argument("--extra-loss-weight", type=float, default=1.0,
                    help="cải tiến #2 (đã KHÔNG ĐẠT) khi = 0.5: trọng số ba loss thêm; bản gốc = 1")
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
STOP_GRADIENT = args.stop_gradient
EXTRA_LOSS_WEIGHT = args.extra_loss_weight
assert not (STOP_GRADIENT and EXTRA_LOSS_WEIGHT != 1), "mỗi lượt chỉ bật một cải tiến"
VARIANT = ("ga_ecbm_sg" if STOP_GRADIENT else
           f"ga_ecbm_w{EXTRA_LOSS_WEIGHT:g}".replace(".", "") if EXTRA_LOSS_WEIGHT != 1 else "ga_ecbm")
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
    # Như data/cub.py của tác giả ECBM: lấy mẫu có hoàn lại theo nghịch đảo tần suất lớp.
    weights = train.labels.bincount(minlength=NUM_CLASSES)[train.labels].double().reciprocal()
    sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True, num_workers=NUM_WORKERS)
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
# Siêu tham số của mã gốc xmed-lab/ECBM (commit d38c43a, configs/cub.json và cub_inference.json)
HIDDEN_DIM, DROPOUT = 512, 0.2
LEARNING_RATE, MOMENTUM, WEIGHT_DECAY = 0.01, 0.9, 4e-5
TRAIN_WEIGHTS = (3.0, 1.0, 1.0)          # λ_xy, λ_xc, λ_cy khi train
PERTURBATION = (0.2, 0.2)                # tỉ lệ ca, tỉ lệ nhóm concept bị xáo trộn cho E_global (cy_augment)


def _gate(hidden, embedding):
    # Cổng nhân embedding của mã gốc: relu(h + h * normalize(e)).
    return F.relu(hidden * (1.0 + F.normalize(embedding, dim=-1, eps=1e-12)))


def perturb_concepts(concepts, state_counts, sample_fraction=0.2, concept_fraction=0.2):
    # Bản categorical của cy_augment: chọn ceil(B·p_sample) ca và ceil(G·p_concept) nhóm, đổi mỗi ô được chọn sang
    # một trạng thái hợp lệ khác (với nhóm nhị phân đúng bằng phép lật bit của mã gốc).
    perturbed = concepts.clone()
    if sample_fraction == 0 or concept_fraction == 0:
        return perturbed
    rows = torch.randperm(len(concepts))[:math.ceil(len(concepts) * sample_fraction)]
    groups = torch.randperm(len(state_counts))[:math.ceil(len(state_counts) * concept_fraction)]
    for group in groups.tolist():
        offsets = torch.randint(1, state_counts[group], (len(rows),))
        rows_device, offsets = rows.to(concepts.device), offsets.to(concepts.device)
        perturbed[rows_device, group] = (perturbed[rows_device, group] + offsets) % state_counts[group]
    return perturbed


GATE_INIT = -1.5   # a_i khởi tạo như GA-ECBM trên Derm7pt trong paper: w(7) ≈ 0.24


class GAECBM(nn.Module):
    """GA-ECBM: giữ E_class và E_concept của ECBM, thay MLP của E_global bằng bảng cộng tính
        E_global(c, y) = −(b_y + Σ_g θ_g(y, c_g)),
    và nhân nhánh ảnh với cổng w(k) = exp(−Σ_{i≤k} softplus(a_i)) khi đã xác minh k nhóm concept.
    Vì cộng tính, posterior của nhãn và concept tính chính xác ở dạng đóng."""

    def __init__(self, backbone, in_features, num_classes=NUM_CLASSES, hidden_dim=HIDDEN_DIM, dropout=DROPOUT,
                 gate_init=GATE_INIT):
        super().__init__()
        self.features = backbone
        self.state_counts = list(STATE_COUNTS)
        self.num_classes = num_classes
        self.dropout = nn.Dropout(p=dropout)
        self.class_embedding = nn.Parameter(torch.randn(num_classes, hidden_dim))
        self.concept_embeddings = nn.ParameterList([nn.Parameter(torch.randn(k, hidden_dim)) for k in self.state_counts])
        self.class_projection = nn.Linear(in_features, hidden_dim)
        self.class_output = nn.Linear(hidden_dim, 1)
        self.concept_projection = nn.Linear(in_features, hidden_dim)
        self.concept_outputs = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in self.state_counts])
        # MLP E_global của ECBM không dùng trong GA-ECBM. Vẫn tạo rồi bỏ đi (không gán vào mô hình) để dãy số ngẫu nhiên
        # khi khởi tạo, và do đó kết quả, trùng với các run trước (lớp GA-ECBM cũ kế thừa ECBM rồi xoá MLP này).
        nn.Linear(len(self.state_counts) * hidden_dim, hidden_dim), nn.Linear(hidden_dim, 1)
        self.theta = nn.ParameterList([nn.Parameter(torch.zeros(num_classes, k)) for k in self.state_counts])
        self.label_bias = nn.Parameter(torch.zeros(num_classes))
        self.gate_steps = nn.Parameter(torch.full((len(self.state_counts),), float(gate_init)))

    def extract_features(self, images):
        return torch.flatten(self.features(images), 1)

    def class_energies(self, features):                      # E_class(x, y): [B, C], như ECBM
        hidden = self.dropout(self.class_projection(features))
        return self.class_output(_gate(hidden[:, None, :], self.class_embedding[None])).squeeze(-1)

    def concept_energies(self, features):                    # E_concept(x, c_g): list [B, K_g], như ECBM
        hidden = self.dropout(self.concept_projection(features))
        return [output(_gate(hidden[:, None, :], embedding[None])).squeeze(-1)
                for output, embedding in zip(self.concept_outputs, self.concept_embeddings)]

    def global_class_energies(self, concepts):               # E_global(c, y) cho profile rời rạc [N, G] -> [N, C]
        score = self.label_bias[None].expand(len(concepts), -1)
        for group, theta in enumerate(self.theta):
            score = score + theta[:, concepts[:, group]].T
        return -score

    def gate(self, verified):                                # w(k), k = số nhóm đã xác minh
        steps = torch.cumsum(F.softplus(self.gate_steps), 0)
        w = torch.exp(-torch.cat([steps.new_zeros(1), steps]))
        return w[verified]

    def posterior_from_energies(self, e_class, e_concepts, mask=None, values=None, class_weight=None):
        # mask [B, G]: nhóm đã xác minh; values [B, G]: trạng thái thật; class_weight [B]: trọng số nhánh ảnh.
        # log p(y | x, c_S) = −w·E_class + b_y + Σ_{g∈S} [−E_g(c*_g) + θ_g(y, c*_g)] + Σ_{g∉S} logsumexp_s [−E_g(s) + θ_g(y, s)]
        # Trả về log p(y | x, c_S) [B, C] và p(c_g | x, c_S) từng nhóm [B, K_g].
        weight = 1.0 if class_weight is None else class_weight[:, None]
        logits = -weight * e_class + self.label_bias[None]
        terms = []
        for group, energy in enumerate(e_concepts):
            t = -energy[:, None, :] + self.theta[group][None]     # [B, C, K_g]
            if mask is not None:
                states = torch.arange(t.shape[-1], device=t.device)[None]
                keep = (~mask[:, group:group + 1]) | (states == values[:, group:group + 1])
                t = t.masked_fill(~keep[:, None, :], -1e4)          # không dùng −inf để gradient không ra NaN
            terms.append(t)
            logits = logits + torch.logsumexp(t, -1)
        log_p_y = logits.log_softmax(-1)
        p_concepts = [(log_p_y.exp()[:, :, None] * t.softmax(-1)).sum(1) for t in terms]
        return log_p_y, p_concepts


def build_model(pretrained=True):
    return GAECBM(build_backbone(pretrained), FEATURE_DIM)


# ==================== 9. Loss và một epoch train (giống notebook) ====================
def draw_interventions(batch, groups):
    # Mỗi ca xác minh từng nhóm với xác suất r ~ U(0, 1); d ~ Bernoulli(0.5) tắt nhánh ảnh; thêm một nhóm chưa xác minh
    # cho số hạng đơn điệu. Rút một lần cho cả batch 64 (trên CPU), để cộng dồn gradient thấy đúng các lần rút như batch đầy đủ.
    mask = torch.rand(batch, groups) < torch.rand(batch, 1)
    drop = torch.rand(batch) < 0.5
    extra = torch.multinomial((~mask).float() + 1e-9, 1).squeeze(1)
    mask_more = mask.clone()
    mask_more[torch.arange(batch), extra] = True
    return {"mask": mask, "drop": drop, "mask_more": mask_more}


def ga_loss(model, images, perturbed, clean, labels, draws, weights=TRAIN_WEIGHTS):
    """Loss chính thức 3:1:1 của ECBM (L_xc và L_cy trên concept đã xáo trộn) + ba loss thêm của GA-ECBM trên concept
    sạch, trọng số 1: posterior (biên của nhãn và concept), can thiệp, đơn điệu."""
    features = model.extract_features(images)
    e_class, e_concepts = model.class_energies(features), model.concept_energies(features)
    loss_xy = F.cross_entropy(-e_class, labels)
    loss_xc = sum(F.cross_entropy(-energy, perturbed[:, g]) for g, energy in enumerate(e_concepts))
    loss_cy = F.cross_entropy(-model.global_class_energies(perturbed), labels)
    w_xy, w_xc, w_cy = weights
    base = w_xy * loss_xy + w_xc * loss_xc + w_cy * loss_cy

    if STOP_GRADIENT:
        # Cải tiến #1: ba loss thêm không đi ngược vào backbone và E_class (E_concept tính lại trên đặc trưng đã
        # detach, nên dropout của E_concept rút thêm một lần). Chúng chỉ cập nhật θ, b_y, cổng và đầu E_concept.
        e_class, e_concepts = e_class.detach(), model.concept_energies(features.detach())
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
    # Cải tiến #2: ba loss thêm nhân EXTRA_LOSS_WEIGHT (bản gốc = 1; nhân 1.0 là phép tính chính xác, kết quả không đổi).
    w = EXTRA_LOSS_WEIGHT
    total = base + w * joint + w * loss_int.mean() + w * mono
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite GA-ECBM training loss")
    parts = {"class": loss_xy, "concept": loss_xc, "global": loss_cy, "joint": joint, "int": loss_int.mean(),
             "mono": mono, "val_like": loss_xy + loss_xc + loss_cy}
    return total, {name: float(value.detach()) for name, value in parts.items()}, (log_p_y, p_concepts)


def train_one_epoch(model, loader, optimizer, device, accumulate=1, max_batches=None):
    # Một bước SGD cho mỗi batch 64; xáo trộn concept và các lần rút can thiệp làm trên cả batch, rồi mới chia micro-batch.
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
    # Chỉ để theo dõi: L_xy + L_xc + L_cy (1:1:1) trên concept xáo trộn, chế độ eval. Vẫn rút các lần can thiệp như khi
    # train để dãy số ngẫu nhiên giống các run trước.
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


# ==================== 10. Chấm validation (giống notebook) ====================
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


@torch.no_grad()
def selection_metrics(model, valid_loader, device):
    # Chẩn đoán validation ở epoch này bằng đúng posterior của evaluate (k = 0, tính trên bản sao CPU), để chọn
    # checkpoint theo Macro F1. Giữ nguyên trạng thái RNG nên quỹ đạo train không đổi.
    with preserved_rng():
        e_class, e_concepts, labels, _ = energies(model, valid_loader, device)
        heads = copy.deepcopy(model).cpu().eval()
        log_p_y, _ = heads.posterior_from_energies(e_class, e_concepts)
    metrics = multiclass_metrics(labels, log_p_y.exp().double().numpy())
    return {key: metrics[key] for key in ("f1_macro", "roc_auc", "accuracy")}


@torch.no_grad()
def evaluate(model, valid_loader, device):
    # Posterior chính xác; can thiệp: nhóm được xác minh cố định về trạng thái thật, nhánh ảnh nhân w(k), nhóm chưa
    # xác minh ước lượng lại từ posterior. Chấm mọi tập con của 7 nhóm.
    e_class, e_concepts, labels, concepts_true = energies(model, valid_loader, device)
    model.cpu().eval()
    log_p_y, p_concepts = model.posterior_from_energies(e_class, e_concepts)
    probabilities = log_p_y.exp().double().numpy()
    concepts_np = concepts_true.numpy()
    concept_pred = np.stack([p.argmax(1).numpy() for p in p_concepts], 1)
    direct_pred = np.stack([energy.argmin(1).numpy() for energy in e_concepts], 1)
    groups = len(CONCEPT_NAMES)
    gate = model.gate(torch.arange(groups + 1))
    image = (-e_class).softmax(1).double().numpy()
    concepts_only, _ = model.posterior_from_energies(e_class, e_concepts, class_weight=torch.zeros(len(labels)))
    unverified_accuracy = {}

    def intervene(subset):
        mask = torch.zeros(len(labels), groups, dtype=torch.bool)
        mask[:, list(subset)] = True
        log_p, p_c = model.posterior_from_energies(e_class, e_concepts, mask, concepts_true,
                                                   gate[len(subset)].expand(len(labels)))
        unverified = [g for g in range(groups) if g not in subset]
        unverified_accuracy[subset] = (float(np.mean([(p_c[g].argmax(1).numpy() == concepts_np[:, g]).mean()
                                                      for g in unverified])) if unverified else None)
        return log_p.exp().double().numpy()

    def extra(subset, _):
        if not subset:
            return {"unverified_concept_accuracy": float((concept_pred == concepts_np).mean())}
        return {"unverified_concept_accuracy": unverified_accuracy[subset]}

    intervention = score_interventions(
        labels, probabilities, intervene,
        "verified groups fixed to the true state, image branch x w(k), unverified groups summed out (exact "
        "posterior); all subsets of each size averaged; k = 0 is the unintervened model", extra)
    return {
        "inference": "exact closed-form posterior (additive E_global), weights (w(k), 1, 1)",
        "validation_metrics": multiclass_metrics(labels, probabilities),
        "validation_metrics_image_only": multiclass_metrics(labels, image),
        "validation_metrics_concepts_only": multiclass_metrics(labels, concepts_only.exp().double().numpy()),
        "validation_concept_metrics": concept_metrics(concepts_np, concept_pred),
        "validation_concept_metrics_direct_energy": concept_metrics(concepts_np, direct_pred),
        "concept_readout": "argmax of the posterior p(c_g | x); *_direct_energy: argmin of E_concept",
        "gate": {"w": gate.tolist(), "a": model.gate_steps.detach().tolist()},
        "theta": {c: model.theta[i].detach().tolist() for i, c in enumerate(CONCEPT_NAMES)},
        "label_bias": model.label_bias.detach().tolist(),
        "intervention": intervention,
        "validation_predictions": prediction_records(valid_table, probabilities,
                                                     concept_record(concepts_np, concept_pred,
                                                                    [p.numpy() for p in p_concepts])),
    }


# ==================== 11. Train một seed (giống notebook) ====================
RECIPE = {
    "author_code": {"repo": "https://github.com/xmed-lab/ECBM", "commit": "d38c43aeb22a44465aa5344af5a3b7bad72211ae"},
    "ga_code": {"repo": "https://github.com/LeNhatHuy-CS/GA-ECBM", "modules": "cub/ga_ecbm.py, cub/ga_litmodel.py"},
    "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT, "optimizer": "SGD (all parameters, gate at the common learning rate)",
    "learning_rate": LEARNING_RATE, "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY,
    "scheduler": "ReduceLROnPlateau on train loss", "train_weights": TRAIN_WEIGHTS,
    "concept_perturbation": PERTURBATION, "class_or_concept_loss_weights": False,
    "official_loss_targets": "perturbed concepts for L_xc and L_cy (author cy_augment modifies the batch in place)",
    "added_losses": "marginal + intervention (r ~ U(0,1) per case, image branch off for half) + monotonicity, "
                    + ("unit weights" if EXTRA_LOSS_WEIGHT == 1 else f"weight {EXTRA_LOSS_WEIGHT:g} each") + ", clean concepts",
    "stop_gradient": ("added losses use E_class.detach() and E_concept on backbone features.detach(): they update theta, "
                      "b_y, the gate and the E_concept head only") if STOP_GRADIENT else False,
    "gate_init": GATE_INIT, "validation_loss": "L_xy + L_xc + L_cy on perturbed concepts, eval mode, logged only",
    "train_sampler": "inverse class-frequency sampling with replacement", "train_drop_last": True,
    "final_checkpoint": checkpoint_note("last"), "concept_states": 28,
}


def epoch_extras(model, device):
    return {"gate_w7": float(model.gate(torch.tensor([7], device=device))[0])}


def run_seed(seed):
    run_dir = run_dir_of(seed)
    pick_best = CHECKPOINT_RULE == "best_f1"
    results_path = run_dir / "validation.json"
    checkpoint_path = run_dir / ("best.pth" if pick_best else "last.pth")
    if results_path.exists():
        print(f"seed {seed}: đã có {results_path}, bỏ qua")
        return
    set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = get_device()
    train_loader, valid_loader = make_loaders()
    config = {**common_config(seed, device), **RECIPE}
    model = build_model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=10)
    run_dir.mkdir(parents=True, exist_ok=True)
    history, best_f1, best_epoch, started_run = [], -1.0, -1, time.time()
    print(f"{RUN_GROUP} | seed {seed} | {device} | {run_dir}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        started = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        losses = train_one_epoch(model, train_loader, optimizer, device, ACCUMULATE, max_batches=MAX_TRAIN_BATCHES)
        scheduler.step(losses["total"])                         # giảm lr theo loss train, như mã gốc
        val_loss = validation_loss(model, valid_loader, device)
        val_stats = selection_metrics(model, valid_loader, device)
        improved = best_f1 < val_stats["f1_macro"]
        if improved:
            best_f1, best_epoch = val_stats["f1_macro"], epoch
        history.append({"epoch": epoch, "lr": lr, "train_loss": losses, "validation_loss": val_loss,
                        "validation": val_stats, "best": improved, **epoch_extras(model, device),
                        "seconds": time.monotonic() - started})
        if improved or not pick_best:
            save_checkpoint(checkpoint_path, epoch=epoch, model_state_dict=model.state_dict(), config=config,
                            history=history)
        if epoch % 10 == 0 or epoch in (1, EPOCHS):
            print(f"  epoch {epoch:3d}/{EPOCHS} | lr {lr:.0e} | train loss {losses['total']:.4f} | "
                  f"val loss {val_loss:.4f} | val F1 {val_stats['f1_macro']:.3f} (tốt nhất {best_f1:.3f} ở epoch "
                  f"{best_epoch}) | {history[-1]['seconds']:.0f}s/epoch", flush=True)
    selected_epoch = best_epoch if pick_best else EPOCHS
    if pick_best:
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model_state_dict"])
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"  chấm validation ở epoch {selected_epoch} và 128 tập con concept...", flush=True)
    evaluation = evaluate(model.to(device), valid_loader, device)
    result = {"model": RUN_GROUP, "hyperparameters": config, "history": history, "selected_epoch": selected_epoch,
              "selection": {"rule": CHECKPOINT_RULE, "metric": "f1_macro" if pick_best else "last epoch",
                            "value_at_selected_epoch": history[selected_epoch - 1]["validation"]["f1_macro"],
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
