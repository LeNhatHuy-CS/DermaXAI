#!/usr/bin/env python
"""Chấm một vòng của chuỗi "Additive vượt ECBM về concept" theo tiêu chí ghi trước (PLAN_concept_grad_gate.md).

    python derm7pt_dx5/posthoc/grade_concept_rounds.py ga_ecbm_cgg          # giai đoạn 1: seed 42 / 123 / 2026

Chỉ đọc validation.json đã kéo về từ Kaggle (tập test không được đọc); không tính toán gì nặng.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "notebooks" / "results" / "derm7pt_dx5"
SUFFIX = "_efficientnet_b3_isic_512_bestf1_paper"
SEEDS = (42, 123, 2026)
# Mốc ghi trong PLAN_concept_grad_gate.md (val, theo seed)
ADDITIVE_CONCEPT_ACC = {42: 0.6903589021815623, 123: 0.6995073891625615, 2026: 0.7044334975369458}
ECBM_CONCEPT_ACC = 0.7094
CRITERIA = [   # (tên, khoá, phép so, ngưỡng)
    ("1a. concept acc >= ECBM 0.7094", "concept_acc", ">=", 0.7094),
    ("1b. concept acc >= Additive + 0.5 điểm (0.7031)", "concept_acc", ">=", 0.7031),
    ("1c. concept acc tăng ở >= 2/3 seed", "seeds_up", ">=", 2),
    ("2. concept Macro F1 >= 0.4272", "concept_f1", ">=", 0.4272),
    ("3a. Macro F1 >= 0.7586", "f1", ">=", 0.7586),
    ("3b. AUC >= 0.9247", "auc", ">=", 0.9247),
    ("4a. w=1 gây hại k1-3 <= 2.14%", "harm13_w1", "<=", 0.0214),
    ("4b. w=1 int AUC >= 0.7743", "int_auc_w1", ">=", 0.7743),
]


def int_auc(curve):
    acc = [c["accuracy"] for c in curve]
    return float(sum(a + b for a, b in zip(acc[:-1], acc[1:])) / (2 * (len(acc) - 1)))


def load(variant, seeds=SEEDS):
    rows = {}
    for seed in seeds:
        v = json.loads((RESULTS / f"{variant}{SUFFIX}" / f"seed{seed}_e100_acc8" / "validation.json").read_text())
        assert v["test_evaluated"] is False
        m, c, iv = v["validation_metrics"], v["validation_concept_metrics"], v["intervention_w1"]
        rows[seed] = {"acc": m["accuracy"], "f1": m["f1_macro"], "auc": m["roc_auc"],
                      "concept_acc": c["overall_concept_accuracy"], "concept_f1": c["overall_f1_macro_all_defined"],
                      "concept_acc_direct": v["validation_concept_metrics_direct_energy"]["overall_concept_accuracy"],
                      "per_group": {g: x["accuracy"] for g, x in c["per_concept"].items()},
                      "help13_w1": iv["help_k1_3"], "harm13_w1": iv["harm_k1_3"],
                      "net13_w1": iv["help_k1_3"] - iv["harm_k1_3"], "acc7_w1": iv["accuracy_k7"],
                      "int_auc_w1": int_auc(iv["curve"]), "epoch": v["selected_epoch"]}
    return rows


def main(variant):
    rows = load(variant)
    keys = [k for k in rows[SEEDS[0]] if k not in ("per_group", "epoch")]
    mean = {k: float(np.mean([rows[s][k] for s in SEEDS])) for k in keys}
    mean["seeds_up"] = sum(rows[s]["concept_acc"] > ADDITIVE_CONCEPT_ACC[s] for s in SEEDS)
    print(f"{variant} | val, seed {SEEDS}")
    for s in SEEDS:
        r = rows[s]
        print(f"  seed {s}: epoch {r['epoch']} | acc {r['acc']:.4f} F1 {r['f1']:.4f} AUC {r['auc']:.4f} | concept acc "
              f"{r['concept_acc']:.4f} (Additive {ADDITIVE_CONCEPT_ACC[s]:.4f}; trực tiếp {r['concept_acc_direct']:.4f}) "
              f"F1 {r['concept_f1']:.4f} | w=1: gây hại {r['harm13_w1']:.2%} lợi ròng {r['net13_w1']:+.2%} "
              f"int AUC {r['int_auc_w1']:.4f}")
    print("  TB:", {k: round(v, 4) for k, v in mean.items()})
    print("  từng nhóm (acc TB):", {g: round(float(np.mean([rows[s]['per_group'][g] for s in SEEDS])), 3)
                                    for g in rows[SEEDS[0]]["per_group"]})
    passed = True
    for name, key, op, threshold in CRITERIA:
        ok = mean[key] >= threshold if op == ">=" else mean[key] <= threshold
        passed &= ok
        print(f"  {'✓' if ok else '✗'} {name}: {mean[key]:.4f}")
    print("  ⇒ giai đoạn 1", "ĐẠT" if passed else "KHÔNG ĐẠT")
    return passed


if __name__ == "__main__":
    main(sys.argv[1])
