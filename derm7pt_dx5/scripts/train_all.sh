#!/usr/bin/env bash
# Train đủ 6 cấu hình x 4 mô hình x 3 seed của Derm7pt 5 lớp trên máy.
#
# Dùng (từ bất kỳ đâu):
#   bash derm7pt_dx5/scripts/train_all.sh                          # một thiết bị: cuda -> mps -> cpu
#   DEVICES=cuda:0,cuda:1 bash derm7pt_dx5/scripts/train_all.sh    # chia seed cho hai GPU
#   PYTHON=.venv/bin/python bash derm7pt_dx5/scripts/train_all.sh --accumulate 2   # tham số thêm chuyển cho train.py
#
# Lượt nào đã có validation.json thì bỏ qua, nên chạy lại sau khi bị ngắt là làm tiếp từ chỗ dừng.
# Cấu hình ISIC cần --isic-weights (mặc định weights/isic2019/best.pth trong repo).
set -euo pipefail
cd "$(dirname "$0")/../.."                 # gốc repo
PYTHON=${PYTHON:-python}

# backbone, khởi tạo, cỡ ảnh: cấu hình chính (B3-ISIC 512) chạy trước
CONFIGS=(
  "efficientnet_b3 isic 512"
  "efficientnet_b3 isic 299"
  "efficientnet_b3 imagenet 299"
  "efficientnet_b0 imagenet 299"
  "resnet50 imagenet 299"
  "vit_b16 imagenet 299"
)
for config in "${CONFIGS[@]}"; do
  read -r backbone init size <<< "$config"
  for model in blackbox cbm ecbm ga_ecbm; do
    echo "=== $model | $backbone | $init | $size"
    "$PYTHON" derm7pt_dx5/train.py --model "$model" --backbone "$backbone" --init "$init" --image-size "$size" \
      ${DEVICES:+--devices "$DEVICES"} "$@"
  done
done
