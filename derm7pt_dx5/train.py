#!/usr/bin/env python
# Train và chấm validation một mô hình Derm7pt 5 lớp trên máy (mặc định CUDA; không có thì MPS; không nữa thì CPU).
#
# Ví dụ (chạy từ gốc repo):
#     python derm7pt_dx5/train.py --model ga_ecbm --backbone efficientnet_b3 --init isic --image-size 512
#     python derm7pt_dx5/train.py --model ecbm --backbone resnet50 --init imagenet --image-size 299
#     python derm7pt_dx5/train.py --model cbm --backbone efficientnet_b0 --init imagenet --image-size 299 \
#         --devices cuda:0,cuda:1        # chia các seed cho hai GPU, mỗi GPU một tiến trình
#
# Kết quả: <--results-dir>/derm7pt_dx5/<nhóm>/seed<seed>_e<epochs>_acc<k>/validation.json và checkpoint được chọn
# (best.pth; last.pth nếu --checkpoint-rule author với ECBM / GA-ECBM). Seed đã có validation.json thì bỏ qua.
# Chỉ dùng validation (203 ảnh); tập test không được đọc.
import subprocess
import sys
import time
from pathlib import Path

import dx5  # noqa: F401  (đặt biến môi trường CUDA / MPS trước khi import torch)
from dx5.cli import add_run_arguments, config_from_args, new_parser


def parse_args(argv=None):
    parser = add_run_arguments(new_parser("Train và chấm validation một mô hình Derm7pt 5 lớp trên máy (mặc định CUDA; không có thì MPS; không nữa thì CPU)."))
    parser.add_argument("--seeds", default="42,123,2026")
    parser.add_argument("--devices", default=None,
                        help="nhiều thiết bị, vd. cuda:0,cuda:1: mỗi thiết bị một tiến trình, seed chia vòng tròn")
    parser.add_argument("--max-train-batches", type=int, default=None, help="chỉ để chạy thử: số batch mỗi epoch")
    return parser.parse_args(argv)


def launch_parallel(argv, devices, seeds, config):
    # Mỗi thiết bị một tiến trình con (chính script này, --device <d> --seeds <phần của d>); log ghi ra file.
    log_dir = Path(config.results_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    # Bỏ --devices / --seeds / --device của lệnh gốc, mỗi tiến trình con nhận giá trị riêng.
    base, skip = [], False
    for index, token in enumerate(argv):
        if skip:
            skip = False
            continue
        name = token.split("=", 1)[0]
        if name in ("--devices", "--seeds", "--device"):
            skip = "=" not in token
            continue
        base.append(token)
    processes = []
    for index, device in enumerate(devices):
        part = seeds[index::len(devices)]
        if not part:
            continue
        log = log_dir / f"{config.run_group}_{device.replace(':', '')}.log"
        command = [sys.executable, str(Path(__file__).resolve()), *base, "--device", device,
                   "--seeds", ",".join(map(str, part))]
        print(f"{device}: seed {part} | log {log}", flush=True)
        processes.append((device, subprocess.Popen(command, stdout=log.open("w"), stderr=subprocess.STDOUT)))
    failed = [device for device, process in processes if process.wait() != 0]
    if failed:
        print("LỖI ở thiết bị", failed, "- xem log trong", log_dir, flush=True)
    return 1 if failed else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    config = config_from_args(args, seeds, args.max_train_batches)
    devices = [d.strip() for d in args.devices.split(",")] if args.devices else []

    from dx5.summary import print_summary
    from dx5.trainers import TRAINERS
    if len(devices) > 1:
        code = launch_parallel(argv, devices, seeds, config)
        print_summary(config, TRAINERS[config.model].has_concepts)
        return code
    if devices:
        config.device = devices[0]

    import torch
    import torchvision
    from dx5.trainers import make_trainer
    print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| GPU:",
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có")
    trainer = make_trainer(config)
    print("Cấu hình:", config.run_group, "| seed", list(config.seeds), "| epoch", config.epochs, "| accumulate",
          config.accumulate, f"(micro-batch {64 // config.accumulate}) | checkpoint", config.checkpoint_rule,
          "| thiết bị", config.device, "| workers", trainer.num_workers)
    started = time.time()
    for seed in config.seeds:
        trainer.run_seed(seed)
    print(f"Xong sau {(time.time() - started) / 60:.0f} phút")
    print_summary(config, trainer.has_concepts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
