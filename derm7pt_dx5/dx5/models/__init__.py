# Các nn.Module của 4 mô hình. Mỗi mô hình nhận một backbone (dx5.backbones.build_backbone) và số chiều đặc trưng.
#
#     StandardModel   Black-box (Koh et al., 2020): ảnh -> 5 lớp, không có concept
#     JointCBM        Joint CBM (Koh et al., 2020): ảnh -> 28 logit thuộc tính -> 5 lớp
#     ECBM            ECBM (Xu et al., 2024): ba năng lượng E_class, E_concept, E_global (MLP) + suy luận gradient
#     GAECBM          GA-ECBM: E_global cộng tính + cổng w(k), posterior dạng đóng
from .blackbox import StandardModel
from .cbm import JointCBM
from .ecbm import ECBM
from .ga_ecbm import GAECBM

__all__ = ["StandardModel", "JointCBM", "ECBM", "GAECBM"]
