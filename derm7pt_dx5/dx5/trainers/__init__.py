# Công thức train và chấm validation của 4 mô hình.
#
#     BaseTrainer          phần chung (dữ liệu, backbone, DataLoader, cấu hình, chấm lại checkpoint)
#     ├── KohTrainer       vòng train của Koh et al.: BlackboxTrainer, CBMTrainer
#     └── EnergyTrainer    vòng train của xmed-lab/ECBM: ECBMTrainer, GAECBMTrainer
#
# make_trainer(config) chọn lớp theo config.model.
from .blackbox import BlackboxTrainer
from .cbm import CBMTrainer
from .ecbm import ECBMTrainer
from .ga_ecbm import GAECBMTrainer

TRAINERS = {"blackbox": BlackboxTrainer, "cbm": CBMTrainer, "ecbm": ECBMTrainer, "ga_ecbm": GAECBMTrainer}


def make_trainer(config, data=None):
    # Trainer của mô hình config.model; data (Derm7ptData) truyền vào để không đọc lại dữ liệu.
    return TRAINERS[config.model](config, data)


__all__ = ["TRAINERS", "make_trainer", "BlackboxTrainer", "CBMTrainer", "ECBMTrainer", "GAECBMTrainer"]
