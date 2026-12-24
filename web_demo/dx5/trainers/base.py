"""BaseTrainer: phần chung của mọi công thức train (dữ liệu, backbone, DataLoader, cấu hình ghi kèm kết quả,
chấm lại một checkpoint). Hai họ vòng train kế thừa lớp này: KohTrainer (Black-box, CBM) và EnergyTrainer
(ECBM, GA-ECBM)."""
import torch

from ..backbones import FEATURE_DIM, STABILIZER_NOTE, VIT_NAME, build_backbone, find_isic_checkpoint, init_record
from ..backbones import install_sgd_warmup_clip
from ..config import BATCH_SIZE
from ..data import Derm7ptData, make_loaders
from ..runtime import default_num_workers, get_device
from ..schema import DX5_CLASSES, DX5_GROUPS, META_SHA256


class BaseTrainer:
    """Khung chung. Lớp con phải định nghĩa:
        name            tên mô hình (blackbox | cbm | ecbm | ga_ecbm)
        sampler         "shuffle" hoặc "balanced" (xem dx5.data.make_loaders)
        has_concepts    mô hình có dự đoán concept và can thiệp không
        make_model(backbone), recipe(), run_seed(seed), evaluate(model, valid_loader, device)
    """

    name = None
    sampler = "shuffle"
    has_concepts = True

    def __init__(self, config, data=None):
        self.config = config
        # Đọc và kiểm dữ liệu một lần cho mọi seed (truyền data vào để dùng lại giữa nhiều trainer).
        self.data = data if data is not None else Derm7ptData(config.data_root)
        self.isic_weights = (find_isic_checkpoint(config.isic_weights, config.data_root)
                             if config.init == "isic" else None)
        self.feature_dim = FEATURE_DIM[config.backbone]
        if config.backbone == "vit_b16":
            install_sgd_warmup_clip()     # chỉ ViT: clip gradient + warmup cho mọi bước SGD
        self.num_workers = default_num_workers(config.device, config.num_workers)

    # ---------- mô hình và dữ liệu ----------
    def make_model(self, backbone):
        raise NotImplementedError

    def build_model(self, pretrained=True):
        """Backbone (ImageNet / ISIC) + đầu của mô hình. pretrained=False: chỉ để nạp lại checkpoint đã train."""
        cfg = self.config
        return self.make_model(build_backbone(cfg.backbone, cfg.init, pretrained, self.isic_weights))

    def make_loaders(self, device):
        """DataLoader train / validation; pin_memory khi dùng CUDA (chỉ tăng tốc chép ảnh lên GPU)."""
        return make_loaders(self.data, self.config.image_size, self.sampler, self.num_workers,
                            pin_memory=device.type == "cuda")

    # ---------- cấu hình ghi vào validation.json và checkpoint ----------
    def recipe(self):
        """Siêu tham số riêng của công thức (theo mã gốc của tác giả)."""
        raise NotImplementedError

    def common_config(self, seed, device):
        cfg = self.config
        return {"model": cfg.run_group, "task": "dx5", "classes": list(DX5_CLASSES),
                "class_grouping": "Derm7PtDatasetGroupInfrequent (jeremykawahara/derm7pt)",
                "class_members": {label: list(names) for label, names in DX5_GROUPS.items()},
                "backbone": cfg.backbone, "pretrained_weights": init_record(cfg.backbone, cfg.init),
                "backbone_trainable": True,
                "seed": seed, "epochs": cfg.epochs, "batch_size": BATCH_SIZE, "image_size": cfg.image_size,
                "image_pipeline": f"train: Resize {cfg.image_size}x{cfg.image_size} -> ColorJitter -> "
                                  f"RandomResizedCrop({cfg.image_size}) -> HFlip; valid: Resize "
                                  f"{cfg.image_size}x{cfg.image_size} only; normalize mean 0.5 / std 2",
                "gradient_accumulation": cfg.accumulate,
                "accumulation_note": "same batches and gradient as batch 64; BatchNorm statistics over the micro-batches",
                **({"backbone_model": VIT_NAME, "optimizer_stabilizer": STABILIZER_NOTE}
                   if cfg.backbone == "vit_b16" else {}),
                "data_sha256": META_SHA256, "device": str(device), "deterministic_algorithms": "warn_only",
                "max_train_batches": cfg.max_train_batches, "source": "dx5 package (derm7pt_dx5/train.py)"}

    def checkpoint_note(self, author_rule):
        """Mô tả quy tắc chọn checkpoint: best_f1 cho cả 4 mô hình, hoặc quy tắc của mã gốc (author_rule)."""
        return ("best validation Macro F1 (argmax decision; first epoch reaching the maximum). The same validation split "
                "is used for reporting, so validation numbers are optimistic for every model alike"
                if self.config.checkpoint_rule == "best_f1" else author_rule)

    # ---------- train / chấm ----------
    def run_seed(self, seed):
        raise NotImplementedError

    def evaluate(self, model, valid_loader, device):
        raise NotImplementedError

    def evaluate_checkpoint(self, path):
        """Chấm lại một checkpoint có sẵn trên validation (không train)."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = self.build_model(pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        device = get_device(self.config.device)
        _, valid_loader = self.make_loaders(device)
        return self.evaluate(model.to(device), valid_loader, device)

    def report_seed(self, seed, minutes, evaluation):
        """Một dòng tóm tắt sau khi xong một seed."""
        m = evaluation["validation_metrics"]
        line = f"seed {seed} xong sau {minutes:.0f} phút | Macro F1 {m['f1_macro']:.4f} | AUC {m['roc_auc']:.4f}"
        if self.has_concepts:
            line += (f" | concept F1 {evaluation['validation_concept_metrics']['overall_f1_macro_all_defined']:.4f}"
                     f" | sửa 1–3 nhóm: acc {evaluation['intervention']['accuracy_k1_3']:.4f}, "
                     f"gây hại {evaluation['intervention']['harm_k1_3']:.2%}")
        print(line, flush=True)
