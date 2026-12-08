"""Chấm cổng bằng chứng cho concept được sửa và được xác nhận trên validation DX5.

Khi trạng thái xác minh khác dự đoán concept ban đầu, dùng đầy đủ số hạng
log p(c_g | x, y). Khi trùng, nhân số hạng với alpha trong [0, 1]. Lý do thử
là kết quả sửa và xác nhận trên các biến thể tại PLAN_correct_vs_confirm.md.

So với cập nhật đầy đủ, chỉ dùng concept được sửa, và hệ số alpha chung
cho mọi concept. Chọn alpha trên 4 fold để giảm harm với mức mất help tối
đa 0.2 điểm %, rồi chấm trên fold còn lại. Cùng ca, seed và mọi tập con
giữa các phương án. Chỉ chấm validation. Tiêu chí k=1..3 là giảm harm 0.5
điểm %, mất help tối đa 0.2 điểm %, lợi ròng dương hơn mốc ở 2/3 seed.
"""

import itertools
import json

import numpy as np

from label_switch_gate import HARM_REDUCTION, HELP_TOLERANCE, HERE, SEEDS, load_seed, rates, summarize

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
OUTPUT = HERE / "results/val_concept_evidence_gate.json"


def candidate_predictions(base, evidence, confirmed, subset_mask):
    """Điểm mới bằng điểm ban đầu cộng các số hạng evidence đã điều tiết."""
    updates = np.einsum("kg,nsgc->nskc", subset_mask, evidence)
    confirm_updates = np.einsum("kg,nsgc->nskc", subset_mask, evidence * confirmed[..., None])
    full_scores = base[:, :, None, :] + updates
    adaptive = [(full_scores - (1 - alpha) * confirm_updates).argmax(axis=-1) for alpha in ALPHAS]
    uniform = [(base[:, :, None, :] + alpha * updates).argmax(axis=-1) for alpha in ALPHAS]
    return adaptive, uniform


def score_fold(candidates, labels, initial_correct, sizes, folds):
    """So các hệ số trên fold hiệu chỉnh và chấm dự đoán ngoài fold."""
    candidate_curves = [rates(pred, initial_correct, labels, sizes) for pred in candidates]
    predictions = np.empty_like(candidates[-1])
    choices = []
    for held_out in folds:
        calibrate = np.ones(len(labels), dtype=bool)
        calibrate[held_out] = False
        help_rates = [c["help"][calibrate, :, 1:4].mean() for c in candidate_curves]
        harm_rates = [c["harm"][calibrate, :, 1:4].mean() for c in candidate_curves]
        eligible = [i for i, value in enumerate(help_rates) if value >= help_rates[-1] - HELP_TOLERANCE]
        selected = min(eligible, key=lambda i: (harm_rates[i], -help_rates[i], -ALPHAS[i]))
        choices.append(ALPHAS[selected])
        predictions[held_out] = candidates[selected][held_out]
    return rates(predictions, initial_correct, labels, sizes), choices


def main():
    cached = [load_seed(seed) for seed in SEEDS]
    labels, source_indices = cached[0].labels, cached[0].source_indices
    if len(labels) != 203 or any(c.source_indices != source_indices or not np.array_equal(c.labels, labels)
                                for c in cached):
        raise ValueError("Cache phải dùng cùng 203 ca validation theo cùng thứ tự")
    base = np.stack([c.base_scores for c in cached], axis=1)
    evidence = np.stack([np.stack(c.evidence, axis=1) for c in cached], axis=1)
    confirmed = np.stack([c.confirmed_concepts for c in cached], axis=1)
    n_groups = confirmed.shape[-1]
    subsets = [s for k in range(n_groups + 1) for s in itertools.combinations(range(n_groups), k)]
    sizes = np.array([len(s) for s in subsets])
    subset_mask = np.array([[g in s for g in range(n_groups)] for s in subsets])
    initial_correct = base.argmax(axis=-1)[..., None] == labels[:, None, None]
    adaptive, uniform = candidate_predictions(base, evidence, confirmed, subset_mask)

    full = rates(adaptive[-1], initial_correct, labels, sizes)
    reference = json.loads((HERE / "results/val_label_switch_gate.json").read_text())
    reference_curve = reference["methods"]["full_update_w1"]["curve"]
    for key in ("accuracy", "help", "harm"):
        np.testing.assert_allclose(full[key].mean(axis=(0, 1)), reference_curve[key], atol=1e-4, rtol=0)
    folds = np.array_split(np.random.default_rng(0).permutation(len(labels)), 5)
    gates = {"full_update_w1": full, "correction_only": rates(adaptive[0], initial_correct, labels, sizes)}
    selections = {}
    for name, candidates in (("confirmation_gate", adaptive), ("uniform_evidence_weight", uniform)):
        gates[name], selections[name] = score_fold(candidates, labels, initial_correct, sizes, folds)
    bootstrap = np.random.default_rng(1).integers(len(labels), size=(2000, len(labels)))
    results = {name: summarize(curve, full, bootstrap) for name, curve in gates.items()}
    baseline = results["full_update_w1"]["mean_k1_3"]
    gated = results["confirmation_gate"]["mean_k1_3"]
    by_seed_gain = (gates["confirmation_gate"]["net"][:, :, 1:4] - full["net"][:, :, 1:4]).mean(axis=(0, 2))
    checks = {"harm_reduced_by_0.5pp": gated["harm"] <= baseline["harm"] - HARM_REDUCTION,
              "help_loss_at_most_0.2pp": gated["help"] >= baseline["help"] - HELP_TOLERANCE,
              "net_improves_2_of_3_seeds": int((by_seed_gain > 0).sum()) >= 2}
    result = {"split": "validation", "n_cases": len(labels), "seeds": SEEDS,
              "share_single_group_verifications_confirming_prediction": float(confirmed.mean()),
              "alpha_grid": ALPHAS, "alpha_by_fold": selections, "methods": results,
              "criteria": checks, "confirmation_gate_passed": all(checks.values())}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, row in results.items():
        print(name, {metric: f"{value:.2%}" for metric, value in row["mean_k1_3"].items()},
              "accuracy k7", f"{row['curve']['accuracy'][7]:.2%}")
    print("Alpha theo fold:", selections)
    print("Tiêu chí:", checks, "Đạt:", result["confirmation_gate_passed"])


if __name__ == "__main__":
    main()
