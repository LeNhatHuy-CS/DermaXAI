"""Tham số dòng lệnh dùng chung cho train.py và evaluate.py."""
import argparse
from pathlib import Path

from .config import BACKBONES, CHECKPOINT_RULES, IMAGE_SIZES, INITS, MODELS, RunConfig

REPO = Path(__file__).resolve().parents[2]      # gốc repo DermaXAI (derm7pt_dx5/dx5/cli.py -> ../../)


def add_run_arguments(parser):
    """Các tuỳ chọn mô tả một lượt chạy (mô hình, backbone, dữ liệu, thiết bị)."""
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--backbone", default="efficientnet_b3", choices=BACKBONES)
    parser.add_argument("--init", default="isic", choices=INITS,
                        help="isic: EfficientNet-B3 fine-tune trên ISIC 2019 (chỉ có cho efficientnet_b3)")
    parser.add_argument("--image-size", type=int, default=512, choices=IMAGE_SIZES,
                        help="resize cả ảnh về vuông; validation thấy trọn ảnh")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--accumulate", type=int, default=8,
                        help="mỗi batch 64 ảnh chia thành bấy nhiêu micro-batch (GPU lớn có thể đặt 1 hoặc 2)")
    parser.add_argument("--checkpoint-rule", default="best_f1", choices=CHECKPOINT_RULES,
                        help="best_f1: epoch có Macro F1 validation cao nhất (cả 4 mô hình); author: như mã gốc "
                             "(Black-box / CBM: accuracy validation cao nhất; ECBM / GA-ECBM: epoch cuối)")
    parser.add_argument("--data-root", default=str(REPO / "Derm7pt"), help="thư mục chứa Derm7pt release_v0")
    parser.add_argument("--isic-weights", default=str(REPO / "weights" / "isic2019" / "best.pth"),
                        help="best.pth của EfficientNet-B3 fine-tune ISIC 2019 (kiểm bằng sha256)")
    parser.add_argument("--results-dir", default=str(REPO / "derm7pt_dx5" / "runs"))
    parser.add_argument("--device", default="auto",
                        help="auto (cuda nếu có, không thì mps, không nữa thì cpu) | cuda | cuda:1 | mps | cpu")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="số tiến trình đọc ảnh; mặc định 4 với CUDA, 0 với MPS / CPU")
    parser.add_argument("--stop-gradient", action="store_true",
                        help="chỉ ga_ecbm, cải tiến #1 (đã KHÔNG ĐẠT): ba loss thêm không cập nhật backbone / E_class")
    parser.add_argument("--extra-loss-weight", type=float, default=1.0,
                        help="chỉ ga_ecbm, cải tiến #2 (đã KHÔNG ĐẠT) khi = 0.5: trọng số ba loss thêm; bản gốc = 1")
    parser.add_argument("--concept-targets", default="clean", choices=("clean", "perturbed"),
                        help="chỉ ga_ecbm: concept của ba loss thêm. perturbed: dùng đúng concept đã xáo trộn của loss "
                             "nền, như mọi chỗ dùng concept trong mã gốc ECBM (bỏ bất đối xứng nhãn sạch)")
    parser.add_argument("--no-gate", action="store_true",
                        help="chỉ ga_ecbm: Additive ECBM không cổng, trọng số nhánh ảnh w(k) = 1 khi train và khi chấm "
                             "(PLAN_nogate_ebm.md, ĐẠT 07/12)")
    return parser


def config_from_args(args, seeds=(42,), max_train_batches=None):
    """RunConfig từ kết quả argparse."""
    return RunConfig(model=args.model, backbone=args.backbone, init=args.init, image_size=args.image_size,
                     seeds=tuple(seeds), epochs=args.epochs, accumulate=args.accumulate,
                     checkpoint_rule=args.checkpoint_rule, data_root=args.data_root,
                     isic_weights=args.isic_weights, results_dir=args.results_dir, device=args.device,
                     num_workers=args.num_workers, max_train_batches=max_train_batches,
                     stop_gradient=args.stop_gradient, extra_loss_weight=args.extra_loss_weight,
                     concept_targets=args.concept_targets, no_gate=getattr(args, "no_gate", False))


def new_parser(description):
    return argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
