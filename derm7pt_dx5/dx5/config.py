"""RunConfig: mọi tuỳ chọn của một lượt chạy (một mô hình, một cấu hình backbone, nhiều seed).

Tên nhóm kết quả và thư mục từng seed giống hệt các runner cũ và notebook Kaggle, để report.py và notebook chấm
test đọc được kết quả mới mà không cần sửa. Ví dụ: ga_ecbm_efficientnet_b3_isic_512_bestf1_paper/seed42_e100_acc8/.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

MODELS = ("blackbox", "cbm", "ecbm", "ga_ecbm")
BACKBONES = ("efficientnet_b0", "efficientnet_b3", "resnet50", "vit_b16")
INITS = ("imagenet", "isic")
IMAGE_SIZES = (299, 512)
CHECKPOINT_RULES = ("best_f1", "author")
CONCEPT_TARGETS = ("clean", "perturbed")
BATCH_SIZE = 64   # batch của mọi công thức gốc; --accumulate chia nó thành micro-batch khi thiếu bộ nhớ GPU


@dataclass
class RunConfig:
    model: str                              # blackbox | cbm | ecbm | ga_ecbm
    backbone: str = "efficientnet_b3"
    init: str = "isic"                      # isic: EfficientNet-B3 fine-tune trên ISIC 2019 (chỉ có cho B3)
    image_size: int = 512                   # resize cả ảnh về vuông; validation thấy trọn ảnh
    seeds: Tuple[int, ...] = (42, 123, 2026)
    epochs: int = 100
    accumulate: int = 8                     # mỗi batch 64 ảnh chia thành bấy nhiêu micro-batch
    checkpoint_rule: str = "best_f1"        # best_f1: epoch có Macro F1 validation cao nhất; author: như mã gốc
    data_root: str = "Derm7pt"              # thư mục chứa release_v0 (images/ và meta/)
    isic_weights: Optional[str] = None      # best.pth ISIC 2019; None: tìm trong data_root theo sha256
    results_dir: str = "runs"
    device: str = "auto"                    # auto: cuda -> mps -> cpu
    num_workers: Optional[int] = None       # None: 4 khi dùng CUDA, 0 với MPS / CPU
    max_train_batches: Optional[int] = None  # chỉ để chạy thử: số batch mỗi epoch
    stop_gradient: bool = False             # GA-ECBM, cải tiến #1 (KHÔNG ĐẠT): ba loss thêm không cập nhật backbone
    extra_loss_weight: float = 1.0          # GA-ECBM, cải tiến #2 (KHÔNG ĐẠT) khi 0.5: trọng số ba loss thêm
    concept_targets: str = "clean"          # GA-ECBM: concept cho ba loss thêm; perturbed = như concept của mã gốc
    disable_intervention_gate: bool = False  # GA-ECBM: giữ trọng số ảnh bằng 1 khi chấm can thiệp
    corrections_only: bool = False         # GA-ECBM: chỉ cập nhật nhãn từ nhóm concept đổi so với k=0
    no_gate: bool = False                  # Additive ECBM không cổng: w(k) = 1 khi train và khi chấm (PLAN_nogate_ebm.md)

    def __post_init__(self):
        self.seeds = tuple(int(seed) for seed in self.seeds)
        checks = [
            (self.model in MODELS, f"model phải là một trong {MODELS}"),
            (self.backbone in BACKBONES, f"backbone phải là một trong {BACKBONES}"),
            (self.init in INITS, f"init phải là một trong {INITS}"),
            (self.image_size in IMAGE_SIZES, f"image_size phải là một trong {IMAGE_SIZES}"),
            (self.checkpoint_rule in CHECKPOINT_RULES, f"checkpoint_rule phải là một trong {CHECKPOINT_RULES}"),
            (self.init == "imagenet" or self.backbone == "efficientnet_b3",
             "Chỉ có checkpoint ISIC 2019 cho EfficientNet-B3"),
            (self.accumulate >= 1 and BATCH_SIZE % self.accumulate == 0, "accumulate phải chia hết 64"),
            (self.epochs >= 1, "epochs phải >= 1"),
            (self.concept_targets in CONCEPT_TARGETS, f"concept_targets phải là một trong {CONCEPT_TARGETS}"),
            (self.model == "ga_ecbm" or (not self.stop_gradient and self.extra_loss_weight == 1
                                         and self.concept_targets == "clean"),
             "stop_gradient / extra_loss_weight / concept_targets chỉ dùng cho ga_ecbm"),
            (self.model == "ga_ecbm" or not self.no_gate, "no_gate chỉ dùng cho ga_ecbm"),
            (sum([self.stop_gradient, self.extra_loss_weight != 1, self.concept_targets != "clean", self.no_gate]) <= 1,
             "mỗi lượt chỉ bật một thay đổi của GA-ECBM"),
            (self.model == "ga_ecbm" or not (self.disable_intervention_gate or self.corrections_only),
             "các tuỳ chọn cổng can thiệp chỉ dùng cho GA-ECBM"),
            (not (self.disable_intervention_gate and self.corrections_only),
             "chọn một chế độ chấm can thiệp GA-ECBM"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @property
    def variant(self):
        """Tên mô hình trong tên nhóm; hai cải tiến đã thử của GA-ECBM có tên riêng."""
        if self.stop_gradient:
            return "ga_ecbm_sg"
        if self.extra_loss_weight != 1:
            return f"ga_ecbm_w{self.extra_loss_weight:g}".replace(".", "")
        if self.concept_targets == "perturbed":
            return "ga_ecbm_pert"
        if self.no_gate:
            return "ga_ecbm_nogate"   # trùng tên nhóm của notebook Kaggle derm7pt_dx5_additive_nogate_ebm
        return self.model

    @property
    def run_group(self):
        """Tên nhóm kết quả, ví dụ ecbm_efficientnet_b3_isic_512_bestf1_paper."""
        isic = "_isic" if self.init == "isic" else ""
        size = "512" if self.image_size == 512 else "299r"
        rule = "_bestf1" if self.checkpoint_rule == "best_f1" else ""
        return f"{self.variant}_{self.backbone}{isic}_{size}{rule}_paper"

    def run_dir(self, seed):
        """Thư mục kết quả của một seed: <results_dir>/derm7pt_dx5/<nhóm>/seed<seed>_e<epochs>[_acc<k>]."""
        name = f"seed{seed}_e{self.epochs}" + (f"_acc{self.accumulate}" if self.accumulate > 1 else "")
        return Path(self.results_dir) / "derm7pt_dx5" / self.run_group / name
