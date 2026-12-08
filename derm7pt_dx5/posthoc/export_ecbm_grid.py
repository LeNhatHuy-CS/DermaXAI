#!/usr/bin/env python
"""Xuất dự đoán ECBM (suy luận gradient chính thức) trên 203 ca validation Derm7pt dx5 cho lưới 6 bộ trọng số vòng 2, ở
đủ 128 tập con nhóm concept, để hiệu chỉnh ECBM bằng cùng cách OOF với Additive ECBM
(~/Desktop/GA-ECBM/posthoc_celeba/PLAN.md, "Bước tiếp 12"). Chỉ validation; đặc trưng lấy từ cache của run_posthoc.py.

    .venv/bin/python derm7pt_dx5/posthoc/export_ecbm_grid.py

Lưu runs/posthoc_cache/ecbm_grid_seed{seed}.npz (thư mục runs/ đã gitignore): pred [6, 128, N], labels [N], grid [6, 3].
Thứ tự tập con giống itertools.product((0, 1), repeat=7); tập con 0 là k = 0 (vòng 1, giống nhau cho mọi bộ trọng số).
Kiểm lại: bộ (0, 0, 3) và (1, 1, 3) phải cho đường accuracy theo k trùng results/val_posthoc*.json.
"""
import itertools
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_posthoc as rp  # noqa: E402  (dx5, đường dẫn, hàm load có kiểm sha256)
import numpy as np  # noqa: E402
import torch  # noqa: E402

GRID = ((0.0, 0.0, 3.0), (1.0, 1.0, 3.0), (0.5, 1.0, 3.0), (0.3, 1.0, 3.0), (1.0, 1.0, 1.0), (0.5, 1.0, 1.0))
SUBSETS = [tuple(g for g, bit in enumerate(bits) if bit) for bits in itertools.product((0, 1), repeat=7)]


def main():
    trainers = {}
    ref = {}
    for name in ("ecbm/official", "ecbm/keep_image"):                    # seed 42 ở file đầu, 123 / 2026 ở file sau
        a = json.loads((HERE / "results" / "val_posthoc.json").read_text())[name]
        b = json.loads((HERE / "results" / "val_posthoc_s123_s2026.json").read_text())[name]
        ref[name] = {**a, **b}
    for seed in (42, 123, 2026):
        start = time.time()
        model, saved, _, _ = rp.load("ecbm", seed, torch.device("cpu"), trainers)
        features, labels, concepts = saved["features"], saved["labels"], saved["concepts"]
        rounds = rp.first_round(model, features, rp.MAX_INFERENCE_STEPS)
        pred0 = rp.merge(rounds)["class_probabilities"].argmax(1)
        pred = np.empty((len(GRID), len(SUBSETS), len(labels)), dtype=np.int64)
        for i, weights in enumerate(GRID):
            pred[i, 0] = pred0
            for s, subset in enumerate(SUBSETS[1:], start=1):
                outputs = []
                for index, begin in enumerate(range(0, len(features), rp.INFERENCE_BATCH)):
                    clamp = {g: concepts[begin:begin + rp.INFERENCE_BATCH, g] for g in subset}
                    outputs.append(rp.official_intervention(model, features[begin:begin + rp.INFERENCE_BATCH],
                                                            rounds[index], clamp, weights,
                                                            max_steps=rp.MAX_INFERENCE_STEPS, **rp.INFERENCE_SETTINGS))
                pred[i, s] = rp.merge(outputs)["class_probabilities"].argmax(1)
        y = np.asarray(labels)
        sizes = np.array([len(s) for s in SUBSETS])
        for i, name in ((0, "ecbm/official"), (1, "ecbm/keep_image")):
            mine = [float((pred[i][sizes == k] == y).mean()) for k in range(8)]
            theirs = [row["accuracy"] for row in ref[name][str(seed)]["curve"]]
            worst = max(abs(a - b) for a, b in zip(mine, theirs))
            print(f"seed {seed} {name}: lệch accuracy theo k tối đa {worst:.4f}", flush=True)
            assert worst < 0.005, (mine, theirs)
        np.savez_compressed(rp.CACHE / f"ecbm_grid_seed{seed}.npz", pred=pred, labels=y, grid=np.array(GRID))
        print(f"seed {seed}: xong {len(GRID)} bộ trọng số trong {(time.time() - start) / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    main()
