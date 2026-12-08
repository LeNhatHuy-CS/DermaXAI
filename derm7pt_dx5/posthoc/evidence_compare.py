#!/usr/bin/env python
"""So bằng chứng concept của lượt 2 với ECBM chuẩn hoá hàng 1 : 1 : 1 trên cùng (ca, nhóm), k = 1 (PLAN_evidence_compare.md).

    python derm7pt_dx5/posthoc/evidence_compare.py

Cả hai: posterior chính xác trên 8 640 tổ hợp, bảng MLP chuẩn hoá hàng, trọng số 1 : 1 : 1. Cặp lớp (y thật, r) cố định
cho cả hai mô hình; Δ = [log p(y) − log p(r)] sau − trước, phần ảnh triệt tiêu. Chỉ validation.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import dx5  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dx5.runtime import get_device  # noqa: E402
from dx5.schema import CONCEPT_NAMES, STATE_COUNTS  # noqa: E402
from exact import concept_energy_sum, ecbm_table, enumerate_combos, exact_posterior  # noqa: E402
from run_posthoc import load  # noqa: E402

SEEDS = (42, 123, 2026)
MODELS = ("ga_ecbm_mlprn_pert", "ecbm")      # lượt 2, ECBM
OUTPUT = HERE / "results" / "evidence_compare.json"
BOOT = 2000


def scores(model, saved):
    """log p(y | x) lúc k = 0 và sau khi xác minh từng nhóm g (k = 1), E_class, dự đoán concept lúc k = 0."""
    combos = enumerate_combos(STATE_COUNTS)
    with torch.no_grad():
        e_class = model.class_energies(saved["features"]).double()
        e_concepts = [e.double() for e in model.concept_energies(saved["features"])]
    table = ecbm_table(model, combos, True)
    concept_sum = concept_energy_sum(e_concepts, combos)
    values = saved["concepts"]

    def post(groups):
        return exact_posterior(e_class, concept_sum, table, combos, (1.0, 1.0, 1.0), groups, values, STATE_COUNTS)

    log_p0, p_c0 = post(())
    after = np.stack([post((g,))[0].numpy() for g in range(len(STATE_COUNTS))], 1)     # [N, G, C]
    concept_pred = np.stack([p.argmax(1).numpy() for p in p_c0], 1)
    return log_p0.numpy(), after, e_class.numpy(), concept_pred


def boot_ci(case_ids, diff, rng):
    """Khoảng tin cậy 95 % của trung bình hiệu, bootstrap theo ca (case_ids: định danh seed:ca của từng cặp)."""
    cases = np.unique(case_ids)
    index = {c: np.where(case_ids == c)[0] for c in cases}
    means = []
    for _ in range(BOOT):
        pick = rng.choice(cases, len(cases))
        rows = np.concatenate([index[c] for c in pick])
        means.append(diff[rows].mean())
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    device = get_device("cpu")
    trainers = {}
    rows = {k: [] for k in ("case", "group", "kind", "d_r2", "d_ecbm")}
    image = {k: [] for k in ("case", "r2", "ecbm")}
    for seed in SEEDS:
        out = {}
        for name in MODELS:
            model, saved, reference, _ = load(name, seed, device, trainers)
            assert reference["test_evaluated"] is False
            out[name] = scores(model, saved)
            labels, values = np.asarray(saved["labels"]), np.asarray(saved["concepts"])
        (lp_a, after_a, ec_a, cp_a), (lp_b, after_b, ec_b, cp_b) = out[MODELS[0]], out[MODELS[1]]
        n = len(labels)
        idx = np.arange(n)
        mean_lp = (lp_a + lp_b) / 2
        mean_lp[idx, labels] = -np.inf
        rival = mean_lp.argmax(1)                                                       # cặp (y, r) chung
        gap = lambda lp: lp[idx, labels] - lp[idx, rival]                               # noqa: E731
        gap0_a, gap0_b = gap(lp_a), gap(lp_b)
        for g in range(len(STATE_COUNTS)):
            d_a = gap(after_a[:, g]) - gap0_a
            d_b = gap(after_b[:, g]) - gap0_b
            ok_a, ok_b = cp_a[:, g] == values[:, g], cp_b[:, g] == values[:, g]
            kind = np.where(~ok_a & ~ok_b, "correct", np.where(ok_a & ok_b, "confirm", "discordant"))
            rows["case"] += [f"{seed}:{i}" for i in idx]
            rows["group"] += [g] * n
            rows["kind"] += kind.tolist()
            rows["d_r2"] += d_a.tolist()
            rows["d_ecbm"] += d_b.tolist()
        wrong = (lp_a.argmax(1) != labels) | (lp_b.argmax(1) != labels)
        image["case"] += [f"{seed}:{i}" for i in idx[wrong]]
        image["r2"] += (-(ec_a[idx, labels] - ec_a[idx, rival]))[wrong].tolist()
        image["ecbm"] += (-(ec_b[idx, labels] - ec_b[idx, rival]))[wrong].tolist()
        print(f"seed {seed}: xong", flush=True)

    rng = np.random.default_rng(0)
    rows = {k: np.array(v) for k, v in rows.items()}
    result = {"definition": "Δ = [log p(y) − log p(r)] after − before, k = 1, exact posterior, row-normalised MLP table, "
                            "weights 1:1:1; r = top rival of the two models' mean log p at k = 0", "kinds": {}}
    print("\nBằng chứng concept Δ (k = 1, gộp 3 seed)    lượt 2 | ECBM | hiệu (KTC 95 %) | lượt 2 < ECBM")
    for kind in ("correct", "confirm", "discordant"):
        sel = rows["kind"] == kind
        diff = rows["d_r2"][sel] - rows["d_ecbm"][sel]
        a, b = rows["d_r2"][sel].mean(), rows["d_ecbm"][sel].mean()
        ci = boot_ci(rows["case"][sel], diff, rng)
        result["kinds"][kind] = {"pairs": int(sel.sum()), "delta_round2": float(a), "delta_ecbm": float(b),
                                 "diff": float(diff.mean()), "diff_ci95": ci,
                                 "relative_diff": float(diff.mean() / b) if b else None,
                                 "share_round2_lower": float((diff < 0).mean()),
                                 "by_group": {CONCEPT_NAMES[g]: [float(rows["d_r2"][sel & (rows["group"] == g)].mean()),
                                                                 float(rows["d_ecbm"][sel & (rows["group"] == g)].mean())]
                                              for g in range(len(STATE_COUNTS)) if (sel & (rows["group"] == g)).any()}}
        print(f"  {kind:10s} {sel.sum():5d} cặp: {a:+.4f} | {b:+.4f} | {diff.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
              f" ({diff.mean() / b:+.0%} so với ECBM) | {(diff < 0).mean():.0%}")
    for kind in ("correct", "confirm"):
        print(f"  theo nhóm ({kind}): " + ", ".join(f"{g} {v[0]:+.3f}/{v[1]:+.3f}"
                                                    for g, v in result["kinds"][kind]["by_group"].items()))
    img = {k: np.array(v) for k, v in image.items()}
    diff = img["r2"] - img["ecbm"]
    ci = boot_ci(img["case"], diff, rng)
    result["image_part_misclassified"] = {"cases": int(len(diff)), "round2": float(img["r2"].mean()),
                                          "ecbm": float(img["ecbm"].mean()), "diff": float(diff.mean()),
                                          "diff_ci95": ci, "share_round2_more_negative": float((diff < 0).mean())}
    print(f"\nPhần ảnh của biên lúc k = 0 trên {len(diff)} ca sai (ít nhất một mô hình): lượt 2 {img['r2'].mean():+.3f} | "
          f"ECBM {img['ecbm'].mean():+.3f} | hiệu {diff.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | lượt 2 âm hơn ở "
          f"{(diff < 0).mean():.0%} ca")
    OUTPUT.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
