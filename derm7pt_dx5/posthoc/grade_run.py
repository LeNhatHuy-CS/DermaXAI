#!/usr/bin/env python
"""Chấm một nhóm kết quả Kaggle (validation.json của 3 seed) theo tiêu chí ghi trước, so với các nhóm mốc.

    python derm7pt_dx5/posthoc/grade_run.py ga_ecbm_mlprn_pert      # tiêu chí M1–M6 của PLAN_ga_mlprn.md

Chỉ đọc validation; tập test không được đọc.
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "notebooks" / "results" / "derm7pt_dx5"
SUFFIX = "_efficientnet_b3_isic_512_bestf1_paper"
SEEDS = (42, 123, 2026)
CLASSES = ("BCC", "NEV", "MEL", "MISC", "SK")
CRITERIA = {   # PLAN_ga_mlprn.md (30/11/2026, ghi trước khi train)
    "ga_ecbm_mlprn_pert": [("1. Macro F1 k=0 >= 0.7486", "F1", ">=", 0.7486),
                           ("2. AUC k=0 >= 0.9289", "AUC", ">=", 0.9289),
                           ("3. concept Macro F1 >= 0.4302", "cF1", ">=", 0.4302),
                           ("4. harm 1-3 <= 2.0%", "harm13", "<=", 0.02),
                           ("5. net 1-3 >= +1.0 point", "net13", ">=", 0.01),
                           ("6. acc k7 - k0 >= +0.01", "k7_k0", ">=", 0.01)],
}
CRITERIA["ga_ecbm_mlprn_detachcls_pert"] = CRITERIA["ga_ecbm_mlprn_pert"]   # lượt 3: PLAN_ga_mlprn_detachcls.md, giữ nguyên 6 điều kiện
BASELINES = ("ecbm", "ga_ecbm_pert", "ga_ecbm_mlprn_pert")


def run_metrics(group):
    rows = []
    for seed in SEEDS:
        v = json.loads((RESULTS / f"{group}{SUFFIX}" / f"seed{seed}_e100_acc8" / "validation.json").read_text())
        assert v["test_evaluated"] is False
        m, iv = v["validation_metrics"], v["intervention"]
        curve = iv["curve"]
        y = np.array([p["y_true"] for p in v["validation_predictions"]])
        pred = np.array([p["y_pred"] for p in v["validation_predictions"]])
        row = {"F1": m["f1_macro"], "AUC": m["roc_auc"], "acc": m["accuracy"],
               "cF1": v["validation_concept_metrics"]["overall_f1_macro_all_defined"],
               "help13": iv["help_k1_3"], "harm13": iv["harm_k1_3"], "net13": iv["help_k1_3"] - iv["harm_k1_3"],
               "acc13": iv["accuracy_k1_3"], "k7_k0": curve[-1]["accuracy"] - curve[0]["accuracy"],
               "harm7": curve[-1]["harm"], "epoch": v["selected_epoch"]}
        if "validation_metrics_image_only" in v:
            row["img_F1"] = v["validation_metrics_image_only"]["f1_macro"]
            row["con_F1"] = v["validation_metrics_concepts_only"]["f1_macro"]
        if "validation_concept_metrics_direct_energy" in v:
            row["cF1_direct"] = v["validation_concept_metrics_direct_energy"]["overall_f1_macro_all_defined"]
        for name, value in zip(CLASSES, f1_score(y, pred, average=None, labels=range(5))):
            row[f"F1_{name}"] = value
        rows.append(row)
    return rows


def main():
    group = sys.argv[1]
    rows = run_metrics(group)
    base = {b: run_metrics(b) for b in BASELINES}
    keys = list(rows[0])
    print(f"{group} (val, 3 seed)".ljust(14 + 30), " | ".join(f"{b:>12s}" for b in BASELINES))
    mean = {}
    for k in keys:
        vals = [r[k] for r in rows]
        mean[k] = st.mean(vals)
        others = " | ".join(f"{st.mean(r[k] for r in base[b]):12.4f}" if k in base[b][0] else f"{'—':>12s}"
                            for b in BASELINES)
        print(f"{k:13s} {' '.join(f'{x:8.4f}' for x in vals)} {mean[k]:8.4f} | {others}")
    if group in CRITERIA:
        results = []
        for name, key, op, threshold in CRITERIA[group]:
            ok = mean[key] >= threshold if op == ">=" else mean[key] <= threshold
            results.append(ok)
            print(f"  {'ĐẠT' if ok else 'KHÔNG ĐẠT':9s} {name}  (giá trị {mean[key]:.4f})")
        print(f"  => {'ĐẠT' if all(results) else 'KHÔNG ĐẠT'} ({sum(results)}/{len(results)})")


if __name__ == "__main__":
    main()
