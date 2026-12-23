#!/usr/bin/env python
# Chấm lại một checkpoint đã train trên validation (không train): chẩn đoán, concept và can thiệp concept.
#
# Ví dụ (chạy từ gốc repo; backbone / init / image-size phải giống lúc train checkpoint):
#     python derm7pt_dx5/evaluate.py --model ga_ecbm --backbone efficientnet_b3 --init isic --image-size 512 \
#         --checkpoint derm7pt_dx5/runs/derm7pt_dx5/ga_ecbm_efficientnet_b3_isic_512_bestf1_paper/seed42_e100_acc8/best.pth
#
# Mỗi mô hình chấm bằng đúng suy luận của nó, như khi train (GA-ECBM: posterior chính xác với cổng w(k) của checkpoint).
# Kết quả ghi vào --output (mặc định <results-dir>/evaluate.json). Chỉ dùng validation; tập test không được đọc.
import sys
from pathlib import Path

import dx5  # noqa: F401  (đặt biến môi trường CUDA / MPS trước khi import torch)
from dx5.cli import add_run_arguments, config_from_args, new_parser


def main(argv=None):
    parser = add_run_arguments(new_parser("Chấm lại một checkpoint đã train trên validation (không train): chẩn đoán, concept và can thiệp concept."))
    parser.add_argument("--checkpoint", required=True, help="best.pth / last.pth do train.py ghi ra")
    parser.add_argument("--output", default=None, help="file JSON kết quả (mặc định <results-dir>/evaluate.json)")
    args = parser.parse_args(argv)
    config = config_from_args(args)

    from dx5.runtime import save_result
    from dx5.trainers import make_trainer
    trainer = make_trainer(config)
    evaluation = trainer.evaluate_checkpoint(Path(args.checkpoint))
    output = Path(args.output) if args.output else Path(config.results_dir) / "evaluate.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_result(output, evaluation)
    m = evaluation["validation_metrics"]
    print(f"{config.run_group} | Macro F1 {m['f1_macro']:.4f} | AUC {m['roc_auc']:.4f} | accuracy {m['accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
