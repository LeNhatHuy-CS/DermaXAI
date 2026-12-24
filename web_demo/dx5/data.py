"""Dữ liệu Derm7pt: đọc release_v0, kiểm sha256, gán nhãn 5 lớp, Dataset, tiền xử lý ảnh và DataLoader.

Chỉ đọc hai split train (413 ca) và valid (203 ca). Tập test không được đọc.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .config import BATCH_SIZE
from .runtime import sha256
from .schema import (CONCEPT_NAMES, CONCEPT_STATES, DX5_CLASSES, DX5_INDEX, EXPECTED_COUNTS, META_SHA256,
                     NUM_CLASSES)


def find_release_v0(root):
    """Tìm thư mục release_v0 (có images/ và meta/) ở bất kỳ độ sâu nào dưới root."""
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        if Path(dirpath).name == "release_v0" and {"images", "meta"} <= set(dirnames):
            return Path(dirpath)
    raise FileNotFoundError(f"Không tìm thấy Derm7pt release_v0 (có images/ và meta/) trong {root}")


class Derm7ptData:
    """Bảng train / valid của Derm7pt: đường dẫn ảnh, nhãn 5 lớp và 7 cột concept.

    Thuộc tính:
        release                 thư mục release_v0
        train_table, valid_table   DataFrame, mỗi dòng một ca (giữ thứ tự của file chia split)
        train_observed_states   {nhóm: các chỉ số trạng thái có mặt trong train}, cho Macro F1 "train-observed"
    """

    def __init__(self, data_root, verbose=True):
        self.release = find_release_v0(data_root)
        for name, digest in META_SHA256.items():
            if sha256(self.release / "meta" / name) != digest:
                raise ValueError(f"{name} khác bản Derm7pt đã dùng cho các run trước")

        meta = pd.read_csv(self.release / "meta" / "meta.csv")
        meta["source_index"] = meta.index
        meta["split"] = None
        for split in ("train", "valid"):            # tập test không được đọc
            meta.loc[pd.read_csv(self.release / "meta" / f"{split}_indexes.csv")["indexes"], "split"] = split
        data = meta[meta["split"].notna()].copy()

        # Bản Derm7pt trên Kaggle viết hoa / thường khác meta.csv ở vài thư mục (vd. FCl/ và FCL/):
        # tra đường dẫn ảnh không phân biệt hoa thường.
        image_files = {}
        for dirpath, _, filenames in os.walk(self.release / "images", followlinks=True):
            for filename in filenames:
                path = Path(dirpath) / filename
                image_files.setdefault(path.relative_to(self.release).as_posix().lower(), path)  # as_posix: chạy được trên Windows
        data["image_path"] = [image_files.get(f"images/{derm}".lower()) for derm in data["derm"]]
        if not data["image_path"].notna().all():
            raise FileNotFoundError(f"Thiếu ảnh: {data.loc[data['image_path'].isna(), 'derm'].tolist()[:5]}")

        data["label"] = data["diagnosis"].map(DX5_INDEX)
        if not data["label"].notna().all():
            raise ValueError(f"Chẩn đoán lạ: {sorted(data.loc[data['label'].isna(), 'diagnosis'].unique())}")
        data["label"] = data["label"].astype(int)
        for name in CONCEPT_NAMES:
            if not data[name].isin(CONCEPT_STATES[name]).all():
                raise ValueError(f"Trạng thái concept lạ trong cột {name}")

        self.train_table = data[data["split"] == "train"].reset_index(drop=True)
        self.valid_table = data[data["split"] == "valid"].reset_index(drop=True)
        for split, table in (("train", self.train_table), ("valid", self.valid_table)):
            counts = np.bincount(table["label"], minlength=NUM_CLASSES).tolist()
            if counts != EXPECTED_COUNTS[split]:
                raise ValueError(f"Số ca {split} {counts} khác {EXPECTED_COUNTS[split]}")

        self.train_observed_states = {name: sorted({CONCEPT_STATES[name].index(v) for v in self.train_table[name].unique()})
                                      for name in CONCEPT_NAMES}
        if verbose:
            print("Derm7pt:", self.release)
            for table in (self.train_table, self.valid_table):
                counts = np.bincount(table["label"], minlength=NUM_CLASSES)
                print(f"  {table['split'][0]:5s} {len(table)} ảnh |",
                      ", ".join(f"{c} {n}" for c, n in zip(DX5_CLASSES, counts)))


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
    """Resize cả ảnh (768x512 -> size x size, không cắt bỏ phần nào), rồi tăng cường CUB của tác giả ECBM / CBM.
    Trả về (transform train, transform validation)."""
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


def make_loaders(data, image_size, sampler, num_workers=0, pin_memory=False):
    """DataLoader train / validation (batch 64).

    sampler:
        "shuffle"   như dataset.load_data của Koh et al. (Black-box, CBM): xáo trộn thường, bỏ batch cuối thiếu
        "balanced"  như data/cub.py của tác giả ECBM (ECBM, GA-ECBM): lấy mẫu có hoàn lại theo nghịch đảo tần suất lớp
    pin_memory chỉ làm việc chép ảnh lên GPU nhanh hơn, không đổi giá trị nào.
    """
    train_transform, valid_transform = image_transforms(image_size)
    train = Derm7ptDataset(data.train_table, train_transform)
    valid = Derm7ptDataset(data.valid_table, valid_transform)
    common = {"num_workers": num_workers, "pin_memory": pin_memory}
    if sampler == "shuffle":
        train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **common)
    elif sampler == "balanced":
        weights = train.labels.bincount(minlength=NUM_CLASSES)[train.labels].double().reciprocal()
        balanced = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
        train_loader = DataLoader(train, batch_size=BATCH_SIZE, sampler=balanced, drop_last=True, **common)
    else:
        raise ValueError(f"sampler phải là 'shuffle' hoặc 'balanced', không phải {sampler!r}")
    valid_loader = DataLoader(valid, batch_size=BATCH_SIZE, shuffle=False, **common)
    return train_loader, valid_loader
