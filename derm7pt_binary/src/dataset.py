import json
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

try:
    from .transforms import get_transforms
except (ImportError, ValueError):
    from transforms import get_transforms

# Danh sách 7 nhóm khái niệm lâm sàng theo bảng kiểm Derm7pt
CONCEPT_NAMES: List[str] = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]

# Số lượng trạng thái rời rạc của từng nhóm khái niệm
CONCEPT_NUM_CLASSES: Dict[str, int] = {
    "pigment_network": 3,
    "streaks": 3,
    "pigmentation": 5,
    "regression_structures": 4,
    "dots_and_globules": 3,
    "blue_whitish_veil": 2,
    "vascular_structures": 8,
}

# Tổng số 28 trạng thái khái niệm
TOTAL_CONCEPT_STATES: int = sum(CONCEPT_NUM_CLASSES.values())

# Vị trí bắt đầu (offset) của từng nhóm trong vector one-hot 28 chiều
CONCEPT_OFFSETS: Dict[str, int] = {}
_offset = 0
for name in CONCEPT_NAMES:
    CONCEPT_OFFSETS[name] = _offset
    _offset += CONCEPT_NUM_CLASSES[name]

DEFAULT_CONCEPT_NUM_CLASSES: Dict[str, int] = dict(CONCEPT_NUM_CLASSES)


# Số trạng thái của từng nhóm suy ra từ label_mapping.json (schema gốc: 28 trạng thái; D4a: 19).
def concept_num_classes_from_mapping(label_mapping: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    return {name: len(label_mapping[name]) for name in CONCEPT_NAMES}


# Kích hoạt schema concept cho cả tiến trình: sửa tại chỗ CONCEPT_NUM_CLASSES / CONCEPT_OFFSETS
# để mọi module đã import hai dict này (runner, metrics, intervention) dùng đúng số trạng thái.
# Gọi qua protocol.load_concept_schema; mỗi lần train/test đều nạp schema từ manifest của chính nó.
def activate_concept_schema(concept_num_classes: Dict[str, int]) -> None:
    global TOTAL_CONCEPT_STATES
    if set(concept_num_classes) != set(CONCEPT_NAMES):
        raise ValueError("Concept schema must define exactly the seven concept groups")
    CONCEPT_NUM_CLASSES.clear()
    CONCEPT_NUM_CLASSES.update({name: int(concept_num_classes[name]) for name in CONCEPT_NAMES})
    CONCEPT_OFFSETS.clear()
    offset = 0
    for concept in CONCEPT_NAMES:
        CONCEPT_OFFSETS[concept] = offset
        offset += CONCEPT_NUM_CLASSES[concept]
    TOTAL_CONCEPT_STATES = offset




class Derm7ptDataset(Dataset):
    # Dataset PyTorch nạp ảnh soi da, nhãn bệnh và các khái niệm lâm sàng
    def __init__(
        self,
        manifest_path: str,
        project_root: str,
        split: Optional[Union[str, List[str]]] = None,
        transform=None,
        label_mapping: Optional[Dict[str, Dict[str, int]]] = None,
    ):
        self.project_root = project_root
        self.transform = transform

        if not os.path.isabs(manifest_path):
            manifest_path = os.path.join(project_root, manifest_path)
        # Ép kiểu tường minh cho cột is_inconsistent_profile để tránh lỗi bool("False") = True
        self.df = pd.read_csv(manifest_path, dtype={"is_inconsistent_profile": bool})

        # Lọc dữ liệu theo tập tương ứng (train, valid, test)
        if split is not None:
            if isinstance(split, str):
                split_val = "valid" if split.lower() in ["val", "valid"] else split.lower()
                self.df = self.df[self.df["split"] == split_val].copy()
            elif isinstance(split, (list, tuple)):
                splits = ["valid" if s.lower() in ["val", "valid"] else s.lower() for s in split]
                self.df = self.df[self.df["split"].isin(splits)].copy()

        self.df = self.df.reset_index(drop=True)

        # Nạp bảng ánh xạ nhãn khái niệm (nguồn duy nhất: label_mapping.json)
        if label_mapping is not None:
            self.label_mapping = label_mapping
        else:
            mapping_file = os.path.join(os.path.dirname(manifest_path), "label_mapping.json")
            assert os.path.exists(mapping_file), (
                f"Thiếu file label_mapping.json tại {mapping_file}. "
                f"File này là nguồn ánh xạ duy nhất, không có bản fallback hardcode."
            )
            with open(mapping_file, "r") as f:
                self.label_mapping = json.load(f)
        # Offset one-hot lấy từ chính label mapping của dataset, không phụ thuộc schema đang kích hoạt.
        self.concept_num_classes = concept_num_classes_from_mapping(self.label_mapping)
        self.concept_offsets: Dict[str, int] = {}
        offset = 0
        for c_name in CONCEPT_NAMES:
            self.concept_offsets[c_name] = offset
            offset += self.concept_num_classes[c_name]
        self.total_concept_states = offset

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, Dict, str, int]]:
        row = self.df.iloc[idx]

        # Đọc ảnh soi da và áp dụng biến đổi
        img_rel_path = row["derm_path_resolved"]
        img_full_path = os.path.join(self.project_root, img_rel_path)
        img = Image.open(img_full_path).convert("RGB")

        if self.transform is not None:
            image_tensor = self.transform(img)
        else:
            image_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        # Nhãn chẩn đoán bệnh (0: Non-Melanoma, 1: Melanoma)
        target_y = int(row["diagnosis_binary"])
        label_tensor = torch.tensor(target_y, dtype=torch.long)

        # Trích xuất nhãn khái niệm: index số nguyên và vector one-hot (28 chiều với schema gốc)
        concept_labels: Dict[str, torch.Tensor] = {}
        concept_indices_list: List[int] = []
        concept_onehot = torch.zeros(self.total_concept_states, dtype=torch.float32)

        for c_name in CONCEPT_NAMES:
            c_str_val = row[c_name]
            c_idx = self.label_mapping[c_name][c_str_val]
            concept_labels[c_name] = torch.tensor(c_idx, dtype=torch.long)
            concept_indices_list.append(c_idx)

            # Đánh dấu bit 1 tại vị trí toàn cục của trạng thái
            global_idx = self.concept_offsets[c_name] + c_idx
            concept_onehot[global_idx] = 1.0

        concept_indices = torch.tensor(concept_indices_list, dtype=torch.long)

        # Siêu dữ liệu phục vụ theo dõi và phân tích ca bệnh
        meta = {
            "case_num": int(row["case_num"]),
            "source_index": int(row["source_index"]),
            "split": str(row["split"]),
            "diagnosis": str(row["diagnosis"]),
            "concept_profile": str(row["concept_profile"]),
            "is_inconsistent": bool(row["is_inconsistent_profile"]),
            "derm_path": str(img_rel_path),
        }

        return {
            "image": image_tensor,
            "label": label_tensor,
            "concept_labels": concept_labels,
            "concept_indices": concept_indices,
            "concept_onehot": concept_onehot,
            "meta": meta,
        }


def compute_diagnosis_weights(manifest_path: str, project_root: str) -> torch.Tensor:
    # Tính trọng số nghịch đảo tần suất lớp chỉ trên tập train: w = N / (2 * N_c)
    if not os.path.isabs(manifest_path):
        manifest_path = os.path.join(project_root, manifest_path)
    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"]

    counts = train_df["diagnosis_binary"].value_counts().to_dict()
    n_total = len(train_df)
    n_0 = counts.get(0, 1)
    n_1 = counts.get(1, 1)

    w0 = n_total / (2.0 * n_0)
    w1 = n_total / (2.0 * n_1)

    return torch.tensor([w0, w1], dtype=torch.float32)


def compute_concept_statistics(
    manifest_path: str,
    project_root: str,
) -> Dict[str, Dict[str, Any]]:
    # Tính số lượng mẫu và trọng số cân bằng cho từng concept chỉ trên tập train.
    # Trạng thái chưa gặp nhận trọng số 0; các trạng thái quan sát được cân bằng theo N / (K_observed * N_c).
    if not os.path.isabs(manifest_path):
        manifest_path = os.path.join(project_root, manifest_path)
    manifest_path = os.path.abspath(manifest_path)

    mapping_path = os.path.join(os.path.dirname(manifest_path), "label_mapping.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Missing concept mapping: {mapping_path}")

    with open(mapping_path, "r", encoding="utf-8") as handle:
        label_mapping = json.load(handle)

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"]
    if train_df.empty:
        raise ValueError("The manifest contains no training samples")

    statistics: Dict[str, Dict[str, Any]] = {}
    for concept_name in CONCEPT_NAMES:
        mapping = label_mapping[concept_name]
        num_classes = len(mapping)
        indices = train_df[concept_name].map(mapping)
        if indices.isna().any():
            unknown_values = sorted(train_df.loc[indices.isna(), concept_name].astype(str).unique())
            raise ValueError(
                f"Unknown train values for concept {concept_name}: {unknown_values}"
            )

        counts = np.bincount(indices.astype(int).to_numpy(), minlength=num_classes)
        observed_states = np.flatnonzero(counts > 0).astype(int).tolist()
        if not observed_states:
            raise ValueError(f"Concept {concept_name} has no observed training states")

        weights = np.zeros(num_classes, dtype=np.float32)
        for state_index in observed_states:
            weights[state_index] = len(train_df) / (
                len(observed_states) * counts[state_index]
            )

        statistics[concept_name] = {
            "counts": counts.astype(int).tolist(),
            "weights": weights.astype(float).tolist(),
            "observed_states": observed_states,
        }

    return statistics


def get_dataloaders(
    manifest_path: str,
    project_root: str,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
    target_size: int = 224,
    augment_train: bool = True,
    use_weighted_sampler: bool = False,
    augmentation_preset: str = "legacy_letterbox",
    include_test: bool = True,
) -> Dict[str, Union[DataLoader, torch.Tensor, Dict[str, Derm7ptDataset]]]:
    # Khởi tạo DataLoader cho 3 tập train, valid, test
    train_transform = get_transforms(
        split="train", target_size=target_size, augment=augment_train,
        augmentation_preset=augmentation_preset,
    )
    eval_transform = get_transforms(split="valid", target_size=target_size, augment=False)

    train_dataset = Derm7ptDataset(
        manifest_path=manifest_path,
        project_root=project_root,
        split="train",
        transform=train_transform,
    )
    valid_dataset = Derm7ptDataset(
        manifest_path=manifest_path,
        project_root=project_root,
        split="valid",
        transform=eval_transform,
    )
    test_dataset = None
    if include_test:
        test_dataset = Derm7ptDataset(
            manifest_path=manifest_path,
            project_root=project_root,
            split="test",
            transform=eval_transform,
        )

    if pin_memory and torch.backends.mps.is_available():
        pin_memory = False

    class_weights = compute_diagnosis_weights(manifest_path, project_root)

    # Bộ lấy mẫu theo trọng số cho tập train nếu cần cân bằng batch
    train_sampler = None
    shuffle_train = True
    if use_weighted_sampler:
        targets = train_dataset.df["diagnosis_binary"].values
        sample_weights = [class_weights[t].item() for t in targets]
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle_train = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    bundle = {
        "train": train_loader,
        "valid": valid_loader,
        "class_weights": class_weights,
        "datasets": {
            "train": train_dataset,
            "valid": valid_dataset,
        },
    }
    if test_dataset is not None:
        bundle["test"] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
        bundle["datasets"]["test"] = test_dataset
    return bundle


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    binary_root = os.path.dirname(current_dir)              # derm7pt_binary/
    project_root = os.path.dirname(binary_root)             # gốc repo, chứa Derm7pt/ (ảnh)
    manifest_path = os.path.join(binary_root, "data", "manifest.csv")

    bundle = get_dataloaders(
        manifest_path=manifest_path,
        project_root=project_root,
        batch_size=8,
        num_workers=0,
        target_size=224,
    )

    print(f"Train: {len(bundle['datasets']['train'])}, Valid: {len(bundle['datasets']['valid'])}, Test: {len(bundle['datasets']['test'])}")
    batch = next(iter(bundle["train"]))
    print(f"Batch image shape: {tuple(batch['image'].shape)}, onehot shape: {tuple(batch['concept_onehot'].shape)}")


# Trạng thái concept nào thực sự xuất hiện trong train, dùng cho Macro-F1 "train-observed".
def compute_train_observed_states(
    train_df: pd.DataFrame, label_mapping: Dict[str, Dict[str, int]]
) -> Dict[str, List[int]]:
    observed: Dict[str, List[int]] = {}
    for c_name in CONCEPT_NAMES:
        observed_vals = train_df[c_name].unique().tolist()
        observed[c_name] = sorted({label_mapping[c_name][v] for v in observed_vals})
    return observed
