#!/usr/bin/env python
"""Chấm lại một checkpoint đã train trên validation (không train): chẩn đoán, concept và can thiệp concept.

Ví dụ (chạy từ gốc repo; backbone / init / image-size phải giống lúc train checkpoint):
    python derm7pt_dx5/evaluate.py --model ga_ecbm --backbone efficientnet_b3 --init isic --image-size 512 \\
        --checkpoint derm7pt_dx5/runs/derm7pt_dx5/ga_ecbm_efficientnet_b3_isic_512_bestf1_paper/seed42_e100_acc8/best.pth

GA-ECBM mặc định cập nhật nhãn từ concept đã đổi trạng thái và ghi evaluate_corrections_only.json.
--gate-off ghi evaluate_gate_off.json, --legacy-image-gate dùng cổng w(k) và ghi evaluate_only.json.
Đặt --output để chọn file kết quả.
Chỉ dùng validation; tập test không được đọc.
"""
import sys
from dataclasses import replace
from pathlib import Path

import dx5  # noqa: F401  (đặt biến môi trường CUDA / MPS trước khi import torch)
from dx5.cli import add_run_arguments, config_from_args, new_parser


def main(argv=None):
    parser = add_run_arguments(new_parser(__doc__.splitlines()[0]))
    parser.add_argument("--checkpoint", required=True, help="best.pth / last.pth do train.py ghi ra")
    parser.add_argument("--output", default=None, help="file JSON kết quả")
    intervention = parser.add_mutually_exclusive_group()
    intervention.add_argument("--gate-off", action="store_true",
                              help="chỉ GA-ECBM: dùng mọi concept đã xác minh, trọng số ảnh bằng 1")
    intervention.add_argument("--corrections-only", action="store_true",
                              help="mặc định của GA-ECBM: chỉ cập nhật nhãn từ concept đã đổi trạng thái")
    intervention.add_argument("--legacy-image-gate", action="store_true",
                              help="chỉ GA-ECBM: chấm lại theo cổng nhánh ảnh w(k) của checkpoint")
    args = parser.parse_args(argv)
    config = config_from_args(args)
    if config.model == "ga_ecbm":
        config = replace(config, disable_intervention_gate=args.gate_off,
                         corrections_only=not (args.gate_off or args.legacy_image_gate))
    elif args.gate_off or args.corrections_only or args.legacy_image_gate:
        parser.error("các tuỳ chọn cổng can thiệp chỉ dùng cho GA-ECBM")

    from dx5.runtime import save_result
    from dx5.trainers import make_trainer
    trainer = make_trainer(config)
    evaluation = trainer.evaluate_checkpoint(Path(args.checkpoint))
    if config.corrections_only:
        default_output = "evaluate_corrections_only.json"
    else:
        default_output = "evaluate_gate_off.json" if config.disable_intervention_gate else "evaluate_only.json"
    output = Path(args.output) if args.output else Path(config.results_dir) / default_output
    output.parent.mkdir(parents=True, exist_ok=True)
    save_result(output, evaluation)
    m = evaluation["validation_metrics"]
    print(f"{config.run_group} | Macro F1 {m['f1_macro']:.4f} | AUC {m['roc_auc']:.4f} | accuracy {m['accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
