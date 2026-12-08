#!/usr/bin/env python
"""Bảng θ của GA-ECBM so với thang 7 điểm, kèm mốc log-odds đếm thẳng từ tập train (chỉ CPU, không chạy mô hình).

Với mỗi trạng thái khác "absent" (21 trạng thái):
    bằng chứng của mô hình = [θ_MEL(s) − θ_NEV(s)] − [θ_MEL(absent) − θ_NEV(absent)]   (trung bình 3 seed)
    mốc đếm               = log-odds MEL / NEV của trạng thái s so với absent trên 413 ca train (cộng 0.5 Haldane)
So hai đại lượng với trọng số thang 7 điểm (2 = tiêu chí chính, 1 = phụ, 0 = không phải tiêu chí) bằng Spearman ρ.
Cùng định nghĩa thang điểm như phân tích của bài báo GA-ECBM (paper_numbers.py). θ đọc từ validation.json (là tham số
của checkpoint, không phụ thuộc split). Tập test không được đọc.

    python derm7pt_dx5/posthoc/theta_checklist.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dx5.data import Derm7ptData  # noqa: E402
from dx5.schema import CONCEPT_STATES, DX5_CLASSES  # noqa: E402

REPO = HERE.parents[1]
RESULTS = REPO / "notebooks" / "results" / "derm7pt_dx5"
CONFIGS = ("efficientnet_b3_isic_512", "efficientnet_b3_isic_299r", "efficientnet_b3_299r", "efficientnet_b0_299r",
           "resnet50_299r", "vit_b16_299r")
CHECKLIST = {("pigment_network", "atypical"): 2, ("blue_whitish_veil", "present"): 2,
             ("vascular_structures", "linear irregular"): 2, ("vascular_structures", "dotted"): 2,
             ("pigmentation", "diffuse irregular"): 1, ("pigmentation", "localized irregular"): 1,
             ("streaks", "irregular"): 1, ("dots_and_globules", "irregular"): 1,
             ("regression_structures", "blue areas"): 1, ("regression_structures", "white areas"): 1,
             ("regression_structures", "combinations"): 1}
MEL, NEV = DX5_CLASSES.index("MEL"), DX5_CLASSES.index("NEV")


def states_and_weights():
    names, weights = [], []
    for concept, states in CONCEPT_STATES.items():
        for state in states[1:]:
            names.append((concept, state))
            weights.append(CHECKLIST.get((concept, state), 0))
    return names, np.array(weights)


def model_evidence(config):
    runs = sorted((RESULTS / f"ga_ecbm_{config}_bestf1_paper").glob("seed*/validation.json"))
    thetas = [json.loads(p.read_text())["theta"] for p in runs]
    evidence = []
    for concept, states in CONCEPT_STATES.items():
        th = np.mean([np.array(t[concept]) for t in thetas], 0)          # [5 lớp, K]
        d = th[MEL] - th[NEV]
        evidence.extend((d[1:] - d[0]).tolist())
    return np.array(evidence), len(runs)


def train_log_odds(train):
    y = train["label"].to_numpy()
    out, counts = [], []
    for concept, states in CONCEPT_STATES.items():
        v = train[concept].map(states.index).to_numpy()
        for i in range(1, len(states)):
            a, b = ((v == i) & (y == MEL)).sum(), ((v == i) & (y == NEV)).sum()
            c, e = ((v == 0) & (y == MEL)).sum(), ((v == 0) & (y == NEV)).sum()
            out.append(np.log((a + .5) / (b + .5)) - np.log((c + .5) / (e + .5)))
            counts.append(int(a + b))
    return np.array(out), counts


def main():
    names, weights = states_and_weights()
    data = Derm7ptData(REPO / "Derm7pt", verbose=False)
    log_odds, counts = train_log_odds(data.train_table)
    baseline = stats.spearmanr(log_odds, weights)
    result = {"definition": __doc__.split("\n\n")[1], "n_states": len(names),
              "log_odds_baseline": {"rho": baseline.correlation, "p": baseline.pvalue}, "configs": {}}
    print(f"Mốc log-odds train (MEL / NEV): ρ = {baseline.correlation:.3f} (p = {baseline.pvalue:.3g}), "
          f"{len(names)} trạng thái")
    for config in CONFIGS:
        evidence, n = model_evidence(config)
        rho = stats.spearmanr(evidence, weights)
        agree = stats.spearmanr(evidence, log_odds)
        result["configs"][config] = {"seeds": n, "rho_checklist": rho.correlation, "p": rho.pvalue,
                                     "rho_vs_log_odds": agree.correlation,
                                     "evidence": {f"{c}: {s}": float(e) for (c, s), e in zip(names, evidence)}}
        print(f"{config:28s} θ vs thang 7 điểm ρ = {rho.correlation:.3f} (p = {rho.pvalue:.3g}) | "
              f"θ vs log-odds ρ = {agree.correlation:.3f}")
    main_cfg = result["configs"]["efficientnet_b3_isic_512"]["evidence"]
    print("\nCấu hình chính, trạng thái có bằng chứng ngược y văn hoặc ít ca train (MEL+NEV):")
    for (concept, state), w, n_train, lo in zip(names, weights, counts, log_odds):
        e = main_cfg[f"{concept}: {state}"]
        flag = (w > 0 and e < 0) or (w == 0 and e > 0.5) or n_train < 5
        if flag:
            print(f"  {concept}: {state:20s} thang {w} | θ {e:+.2f} | log-odds {lo:+.2f} | {n_train} ca train")
    result["train_cases_mel_nev_by_state"] = {f"{c}: {s}": n for (c, s), n in zip(names, counts)}
    result["log_odds"] = {f"{c}: {s}": float(v) for (c, s), v in zip(names, log_odds)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "theta_checklist.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
