#!/usr/bin/env python
"""Gộp kết quả hậu kiểm (mọi file results/val_posthoc*.json), in bảng trung bình 3 seed và chấm tiêu chí trong PLAN.md.

    python derm7pt_dx5/posthoc/summarize.py
Ghi results/val_posthoc_summary.json.
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = ("42", "123", "2026")
# Mốc trong PLAN.md (val, trung bình 3 seed, lấy từ validation.json trước khi chạy)
ECBM_F1, ECBM_AUC, ECBM_CONCEPT_F1 = 0.7586, 0.9105, 0.4160
GA_NET = 0.0023
GA_HARM = 0.0218


def load_all():
    merged = {}
    for path in sorted((HERE / "results").glob("val_posthoc*.json")):
        if path.name.endswith("summary.json"):
            continue
        for variant, seeds in json.loads(path.read_text()).items():
            merged.setdefault(variant, {}).update(seeds)
    return merged


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def row(results):
    get = {
        "f1": lambda r: r["k0"]["f1_macro"], "auc": lambda r: r["k0"]["roc_auc"], "acc0": lambda r: r["k0"]["accuracy"],
        "concept_f1": lambda r: r["concept"]["f1_macro"] if r["concept"] else None,
        "help13": lambda r: r["intervention"]["help_k1_3"], "harm13": lambda r: r["intervention"]["harm_k1_3"],
        "net13": lambda r: r["intervention"]["net_k1_3"],
        "harm13_of_correct": lambda r: r["intervention"]["harm_k1_3_of_correct"],
        "acc13": lambda r: r["intervention"]["accuracy_k1_3"], "acc7": lambda r: r["intervention"]["accuracy_k7"],
        "k7_minus_k0": lambda r: r["intervention"]["acc_k7_minus_k0"],
        "f1_7": lambda r: r["intervention"]["f1_macro_k7"],
    }
    out = {"seeds": sorted(results, key=int)}
    for key, fn in get.items():
        m, s = mean_sd([fn(results[seed]) for seed in out["seeds"]])
        out[key], out[key + "_sd"] = m, s
    out["recheck_passed"] = all(r.get("recheck", {}).get("passed", True) for r in results.values())
    out["curve_accuracy"] = [st.mean(results[s]["curve"][k]["accuracy"] for s in out["seeds"]) for k in range(8)]
    out["curve_harm"] = [st.mean(results[s]["curve"][k]["harm"] for s in out["seeds"]) for k in range(8)]
    return out


def criteria(r):
    checks = {
        "A1 Macro F1 k=0 >= 0.7486": r["f1"] >= ECBM_F1 - 0.01,
        "A2 AUC k=0 >= 0.9105": r["auc"] >= ECBM_AUC,
        "A3 harm 1-3 <= 2.0%": r["harm13"] <= 0.02,
        "A4 net 1-3 >= +1.0 point": r["net13"] >= 0.01,
        "A5 acc k7 - k0 >= +0.01": r["k7_minus_k0"] >= 0.01,
        "A6 concept Macro F1 >= 0.4060": r["concept_f1"] is not None and r["concept_f1"] >= ECBM_CONCEPT_F1 - 0.01,
    }
    return checks, all(checks.values())


def main():
    merged = load_all()
    table = {variant: row(seeds) for variant, seeds in merged.items()}
    header = (f"{'variant':24s} {'n':>2s} {'F1':>6s} {'AUC':>6s} {'cF1':>6s} {'acc0':>6s} {'acc1-3':>6s} {'help':>6s} "
              f"{'harm':>6s} {'net':>6s} {'acc7':>6s} {'k7-k0':>7s} recheck")
    print(header)
    for variant, r in table.items():
        cf1 = f"{r['concept_f1']:.4f}" if r["concept_f1"] is not None else "  —   "
        print(f"{variant:24s} {len(r['seeds']):2d} {r['f1']:.4f} {r['auc']:.4f} {cf1} {r['acc0']:.4f} {r['acc13']:.4f} "
              f"{r['help13']:6.2%} {r['harm13']:6.2%} {r['net13']:+6.2%} {r['acc7']:.4f} {r['k7_minus_k0']:+.4f} "
              f"{'OK' if r['recheck_passed'] else 'FAIL'}")
    verdict = {}
    candidates = [v for v in ("ecbm/rownorm_111", "ecbm/rownorm_113") if v in table and len(table[v]["seeds"]) == 3]
    if len(candidates) == 2:
        chosen = max(candidates, key=lambda v: table[v]["net13"])
        checks, passed = criteria(table[chosen])
        verdict = {"chosen_by_val_net_k1_3": chosen, "checks": checks, "passed": passed}
        print(f"\nHướng A — biến thể chọn theo lợi ròng 1–3 trên val: {chosen}")
        for name, ok in checks.items():
            print(f"  {'ĐẠT' if ok else 'KHÔNG ĐẠT':9s} {name}")
        print(f"  => {'ĐẠT' if passed else 'KHÔNG ĐẠT'}")
        for other in candidates:
            if other != chosen:
                print(f"  (biến thể còn lại {other}: {'ĐẠT' if criteria(table[other])[1] else 'KHÔNG ĐẠT'})")
    if "ecbm/keep_image" in table and len(table["ecbm/keep_image"]["seeds"]) == 3:
        k = table["ecbm/keep_image"]
        ga_net = table["ga_ecbm/posterior"]["net13"] if "ga_ecbm/posterior" in table else GA_NET
        ga_harm = table["ga_ecbm/posterior"]["harm13"] if "ga_ecbm/posterior" in table else GA_HARM
        weak = k["harm13"] <= ga_harm + 0.01 and k["net13"] >= ga_net
        verdict["keep_image"] = ("advantage of GA mainly from the official 0:0:3 protocol" if weak
                                 else "GA advantage holds against the keep-image baseline")
        print(f"\nkeep_image: {verdict['keep_image']}")
    (HERE / "results" / "val_posthoc_summary.json").write_text(json.dumps({"table": table, "verdict": verdict},
                                                                           indent=1))


if __name__ == "__main__":
    main()
