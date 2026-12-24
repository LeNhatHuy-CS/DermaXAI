#!/usr/bin/env python
"""Kiểm tra gói đã nạp đúng mô hình: chạy infer.py trên vài ca validation của Derm7pt và so với kết quả đã ghi lúc
chấm trên Kaggle (expected/val_seed42.json). Cần bản Derm7pt release_v0 bạn tự tải (xem README).

    python check_kit.py                       # Derm7pt/ nằm trong thư mục gói
    python check_kit.py --data /duong/dan/Derm7pt --device cpu

Sai lệch nhỏ (cỡ 1e-3) là bình thường vì khác GPU / CPU. ECBM được so trên cả batch 64 ca đầu, vì suy luận gradient của
ECBM tối ưu theo trung bình cả batch (một ảnh lẻ cho kết quả hơi khác, đó là tính chất của mã gốc).
"""
import argparse
import json
import sys

import torch

from infer import KIT, DermDemo
from dx5.data import Derm7ptData
from dx5.models.ecbm import first_round, merge

TOLERANCE = {"ga_ecbm": 5e-3, "blackbox": 5e-3, "cbm": 5e-3, "ecbm": 2e-2}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(KIT / "Derm7pt"), help="thư mục chứa release_v0")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    expected = json.loads((KIT / "expected" / "val_seed42.json").read_text())
    table = Derm7ptData(args.data, verbose=False).valid_table        # kiểm sha256 file meta: đúng bản Derm7pt
    path = dict(zip(table["source_index"].astype(int), table["image_path"]))
    demo = DermDemo(device=args.device)
    print(f"Thiết bị: {demo.device}")
    worst, ok = {}, True

    # 1. Từng ca mẫu (mọi lớp): xác suất 5 lớp và điểm khái niệm của Black-box, CBM, GA-ECBM.
    for source_index in expected["sample_source_indexes"]:
        case = demo.analyze(path[source_index])
        for name, out in case.results.items():
            if name == "ecbm":
                continue
            want = expected["models"][name][str(source_index)]
            diffs = [abs(a - b) for a, b in zip(out["probabilities"].values(), want["probabilities"])]
            if "concept_probabilities" in want:
                for group, values in want["concept_probabilities"].items():
                    diffs += [abs(a - b) for a, b in zip(out["concepts"][group]["scores"].values(), values)]
            worst[name] = max(worst.get(name, 0.0), max(diffs))
        # phân rã GA-ECBM phải cộng đúng (explain tự kiểm) và các lần sửa phải chạy được
        verified = {"pigment_network": "atypical", "blue_whitish_veil": "present"}
        demo.explain(case, verified)
        after = demo.intervene(case, verified)
        assert after["ga_ecbm"]["concepts"]["pigment_network"]["prediction"] == "atypical"
        # lưu rồi mở lại ca: kết quả phải giống hệt (cả khi đã sửa khái niệm)
        reopened = demo.import_case(json.loads(json.dumps(demo.export_case(case))))
        again = demo.intervene(reopened, verified)
        for name in after:
            assert after[name]["probabilities"] == again[name]["probabilities"], name
        # sửa lần lượt: bước 0 = chưa sửa, bước cuối = sửa tất cả các nhóm đã cho
        sweep = demo.sweep(case, verified, target="MEL")
        assert len(sweep["steps"]) == len(verified) + 1
        for name in after:
            assert sweep["steps"][0]["models"][name]["probabilities"] == case.results[name]["probabilities"]
            assert sweep["steps"][-1]["models"][name]["probabilities"] == after[name]["probabilities"]

    # 2. ECBM: batch 64 ca validation đầu, như lúc chấm.
    batch = [path[s] for s in expected["ecbm_batch_source_indexes"]]
    model, head = demo.models["ecbm"], demo.heads["ecbm"]
    with torch.no_grad():
        features = torch.cat([model.extract_features(torch.cat([demo.load_image(p) for p in batch[i:i + 8]])
                                                     .to(demo.device)).cpu() for i in range(0, len(batch), 8)])
    probabilities = merge(first_round(head, features))["class_probabilities"]
    worst["ecbm"] = float(abs(probabilities - expected["ecbm_batch_probabilities"]).max())

    print(f"{'Mô hình':10s} {'sai lệch lớn nhất':>18s} {'ngưỡng':>8s}")
    for name, diff in worst.items():
        passed = diff <= TOLERANCE[name]
        ok &= passed
        print(f"{name:10s} {diff:18.2e} {TOLERANCE[name]:8.0e}  {'ĐẠT' if passed else 'KHÔNG ĐẠT'}")
    print("Kết quả: ĐẠT, gói dùng được." if ok else "Kết quả: KHÔNG ĐẠT, xem lại phiên bản thư viện hoặc file.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
