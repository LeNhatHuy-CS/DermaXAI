"""Chấm cổng đổi nhãn trên cache validation DX5 B3-ISIC 512.

Giữ posterior Additive w=1. Với k=1..3, khi nhãn ban đầu và nhãn sau xác minh
bất đồng, so ngưỡng biên sau xác minh với hồi quy logistic L2 (C=1) dự đoán
ba kết cục. Đặc trưng là biên giữa đúng hai nhãn trước và sau xác minh, và
chênh lệch điểm của riêng nhánh ảnh. Điểm là P(giúp) - P(gây hại).

Chia 5 fold theo ca, dùng chung cho các seed và mọi tập con. Ngưỡng chọn
bằng dự đoán ngoài fold trên 4 fold huấn luyện: tối thiểu gây hại trong
phạm vi mất tối đa 0.2 điểm % giúp so với cập nhật đầy đủ. Chấm trên fold
giữ lại. Tiêu chí là giảm gây hại ít nhất 0.5 điểm %, mất tối đa 0.2 điểm %
giúp, và lợi ròng cao hơn ngưỡng biên ở ít nhất 2/3 seed. Khớp mốc w=1 với
hậu kiểm đã lưu trước khi chấm. Tập test không được đọc.
"""

import itertools
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from numpy.core.multiarray import _reconstruct
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE.parent / "runs" / "posthoc_cache"
REFERENCE = REPO / "notebooks/results/derm7pt_dx5/ga_ecbm_efficientnet_b3_isic_512_bestf1_paper"
OUTPUT = HERE / "results/val_label_switch_gate.json"
SEEDS = (42, 123, 2026)
HELP_TOLERANCE = 0.002
HARM_REDUCTION = 0.005


class ValidationSeed(NamedTuple):
    labels: np.ndarray
    source_indices: list
    image_scores: np.ndarray
    base_scores: np.ndarray
    evidence: list
    image_gate: np.ndarray
    confirmed_concepts: np.ndarray


def load_seed(seed):
    reference = json.loads((REFERENCE / f"seed{seed}_e100_acc8/validation.json").read_text())
    safe_globals = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
                    type(np.dtype("int64"))]
    with torch.serialization.safe_globals(safe_globals):
        cache = torch.load(CACHE / f"ga_ecbm_energies_seed{seed}.pt", map_location="cpu", weights_only=True)
    labels = np.asarray(cache["labels"])
    examples = reference["validation_predictions"]
    values = np.asarray(cache["values"])
    concept_names = list(examples[0]["concept_true"])
    if (reference["test_evaluated"] or cache["checkpoint_sha256"] != reference["checkpoint_sha256"]
            or not np.array_equal(labels, [item["y_true"] for item in examples])
            or not np.array_equal(values, [[item["concept_true"][name] for name in concept_names]
                                           for item in examples])):
        raise ValueError(f"Cache validation sai checkpoint hoặc thứ tự ca ở seed {seed}")

    image_scores = -np.asarray(cache["e_class"], dtype=np.float64)
    base_scores = image_scores + np.asarray(cache["base"], dtype=np.float64)
    if not np.array_equal(base_scores.argmax(axis=-1), [item["y_pred"] for item in examples]):
        raise ValueError(f"Dự đoán k=0 chưa khớp ở seed {seed}")
    evidence = [np.asarray(log_probs, dtype=np.float64)[np.arange(len(labels)), :, values[:, group]]
                for group, log_probs in enumerate(cache["lpg"])]
    concept_predictions = np.array([[item["concept_pred"][name] for name in concept_names] for item in examples])
    return ValidationSeed(labels, [item["source_index"] for item in examples], image_scores, base_scores,
                          evidence, cache["gate"].numpy(), values == concept_predictions)


def fit_scores(features, outcome, weights, training, evaluation, case_ids):
    """Tính P(giúp) − P(gây hại) cho các lượt bất đồng ngoài phần fit."""
    y = outcome[training]
    classes = np.unique(y)
    if len(classes) == 1:
        return np.full(evaluation.sum(), classes[0], dtype=float)
    fit_weight = weights[training].copy()
    fit_weight *= len(np.unique(case_ids[training])) / fit_weight.sum()
    scaler = StandardScaler().fit(features[training], sample_weight=fit_weight)
    model = LogisticRegression(C=1.0, max_iter=500)
    model.fit(scaler.transform(features[training]), y, sample_weight=fit_weight)
    return model.predict_proba(scaler.transform(features[evaluation])) @ model.classes_


def choose_threshold(scores, outcomes, weights, n_case_seed):
    """Tối thiểu harm trong giới hạn help bị mất, xử lý các điểm bằng nhau cùng lúc."""
    order = np.argsort(-scores, kind="stable")
    scores, outcomes, weights = scores[order], outcomes[order], weights[order]
    help_prefix = np.r_[0.0, np.cumsum(weights * (outcomes == 1))]
    harm_prefix = np.r_[0.0, np.cumsum(weights * (outcomes == -1))]
    cutoffs = np.r_[0, np.flatnonzero(scores[:-1] != scores[1:]) + 1, len(scores)]
    allowed = cutoffs[help_prefix[cutoffs] >= help_prefix[-1] - HELP_TOLERANCE * n_case_seed - 1e-12]
    best = min(allowed, key=lambda i: (harm_prefix[i], -help_prefix[i], -i))
    if best == 0:
        return np.inf
    if best == len(scores):
        return -np.inf
    return scores[best - 1]


def evaluate_switches(case_ids, features, outcomes, weights, fold_by_case):
    """Dự đoán ngoài fold và hiệu chỉnh ngưỡng trong từng phần huấn luyện."""
    folds = fold_by_case[case_ids]
    post_margin = features[:, 1]
    learned_scores = np.empty(len(folds))
    margin_accept = np.zeros(len(folds), dtype=bool)
    learned_accept = np.zeros(len(folds), dtype=bool)
    thresholds = []
    for outer in range(5):
        held_out = folds == outer
        training = ~held_out
        n_case_seed = int((fold_by_case != outer).sum()) * len(SEEDS)
        inner_scores = np.empty(len(folds))
        for inner in range(5):
            if inner == outer:
                continue
            calibration = folds == inner
            inner_scores[calibration] = fit_scores(features, outcomes, weights, training & ~calibration,
                                                   calibration, case_ids)
        learned_scores[held_out] = fit_scores(features, outcomes, weights, training, held_out, case_ids)
        thresholds_fold = {}
        for name, scores, calibration_scores, accept in (
            ("posterior_margin", post_margin, post_margin, margin_accept),
            ("learned_switch", learned_scores, inner_scores, learned_accept),
        ):
            threshold = choose_threshold(calibration_scores[training], outcomes[training], weights[training],
                                         n_case_seed)
            accept[held_out] = scores[held_out] >= threshold
            thresholds_fold[name] = (float(threshold) if np.isfinite(threshold)
                                     else "all" if threshold < 0 else "none")
        thresholds.append(thresholds_fold)
    return margin_accept, learned_accept, learned_scores, thresholds


def rates(prediction, base_correct, labels, sizes):
    correct = prediction == labels[:, None, None]
    help_rate = correct & ~base_correct
    harm_rate = ~correct & base_correct
    # Giữ [ca, seed, k] để tính KTC ghép cặp theo ca và kết quả từng seed.
    curves = {key: np.stack([value[:, :, sizes == k].mean(axis=2) for k in range(8)], axis=2)
              for key, value in (("accuracy", correct), ("help", help_rate), ("harm", harm_rate))}
    curves["net"] = curves["help"] - curves["harm"]
    return curves


def summarize(curves, reference, bootstrap):
    k13 = {key: value[:, :, 1:4].mean(axis=2) for key, value in curves.items()}
    ci95 = {}
    for key, value in k13.items():
        delta_by_case = (value - reference[key][:, :, 1:4].mean(axis=2)).mean(axis=1)
        ci95[key] = np.quantile(delta_by_case[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()
    return {"mean_k1_3": {k: float(v.mean()) for k, v in k13.items()},
            "per_seed_k1_3": {str(seed): {k: float(v[:, i].mean()) for k, v in k13.items()}
                             for i, seed in enumerate(SEEDS)},
            "curve": {k: v.mean(axis=(0, 1)).tolist() for k, v in curves.items()},
            "case_bootstrap_delta_vs_full_ci95_k1_3": ci95}


def main():
    cached = [load_seed(seed) for seed in SEEDS]
    labels, case_numbers = cached[0].labels, cached[0].source_indices
    if len(labels) != 203 or any(not np.array_equal(row.labels, labels) or row.source_indices != case_numbers
                                for row in cached):
        raise ValueError("Các seed phải cùng 203 ca validation và cùng thứ tự")
    image = np.stack([row.image_scores for row in cached], axis=1)
    base = np.stack([row.base_scores for row in cached], axis=1)
    evidence = np.stack([np.stack(row.evidence, axis=1) for row in cached], axis=1)
    sizes = np.array([k for k in range(8) for _ in itertools.combinations(range(7), k)])
    subsets = [s for k in range(8) for s in itertools.combinations(range(7), k)]
    update = np.stack([evidence[:, :, s, :].sum(axis=2) for s in subsets], axis=2)
    logits = base[:, :, None, :] + update
    full = logits.argmax(axis=-1)
    original_weights = np.stack([row.image_gate for row in cached])[:, sizes]
    original = (logits + (original_weights - 1)[None, :, :, None] * image[:, :, None, :]).argmax(axis=-1)
    initial = full[:, :, :1]
    base_correct = initial == labels[:, None, None]
    curves = {"full_update_w1": rates(full, base_correct, labels, sizes),
              "original_wk": rates(original, base_correct, labels, sizes)}
    reference = curves["full_update_w1"]
    recorded = json.loads((HERE / "results/val_posthoc_summary.json").read_text())["table"]
    for name, prior in (("full_update_w1", "ga_ecbm/gate_off"), ("original_wk", "ga_ecbm/posterior")):
        np.testing.assert_allclose(curves[name]["accuracy"].mean(axis=(0, 1)), recorded[prior]["curve_accuracy"],
                                   atol=1e-4, rtol=0, err_msg=f"Mốc {name} không khớp")

    cases, seeds, masks = np.nonzero((full != initial) & ((sizes >= 1) & (sizes <= 3))[None, None, :])
    old, new = initial[cases, seeds, 0], full[cases, seeds, masks]
    features = np.column_stack((base[cases, seeds, old] - base[cases, seeds, new],
                                logits[cases, seeds, masks, new] - logits[cases, seeds, masks, old],
                                image[cases, seeds, new] - image[cases, seeds, old]))
    outcome = (new == labels[cases]).astype(int) - (old == labels[cases]).astype(int)
    weights = 1.0 / (3 * np.bincount(sizes)[sizes[masks]])
    fold_by_case = np.empty(len(labels), dtype=int)
    for fold, indices in enumerate(np.array_split(np.random.default_rng(0).permutation(len(labels)), 5)):
        fold_by_case[indices] = fold

    margin, learned, scores, thresholds = evaluate_switches(cases, features, outcome, weights, fold_by_case)
    for name, accept in (("posterior_margin", margin), ("learned_switch", learned)):
        prediction = full.copy()
        prediction[cases, seeds, masks] = np.where(accept, new, old)
        curves[name] = rates(prediction, base_correct, labels, sizes)

    bootstrap = np.random.default_rng(1).integers(len(labels), size=(2000, len(labels)))
    summaries = {name: summarize(curve, reference, bootstrap) for name, curve in curves.items()}
    for name, accept in (("posterior_margin", margin), ("learned_switch", learned)):
        summaries[name]["share_switches_accepted"] = float(np.average(accept, weights=weights))
    full_mean = summaries["full_update_w1"]["mean_k1_3"]
    learned_mean = summaries["learned_switch"]["mean_k1_3"]
    beats_margin = (curves["learned_switch"]["net"][:, :, 1:4] - curves["posterior_margin"]["net"][:, :, 1:4]
                    ).mean(axis=(0, 2))
    checks = {"harm_reduced_by_0.5pp": learned_mean["harm"] <= full_mean["harm"] - HARM_REDUCTION,
              "help_loss_at_most_0.2pp": learned_mean["help"] >= full_mean["help"] - HELP_TOLERANCE,
              "beats_margin_2_of_3_seeds": int((beats_margin > 0).sum()) >= 2}
    useful = outcome != 0
    result = {"split": "validation", "n_cases": len(labels), "seeds": SEEDS, "screened_k": [1, 2, 3],
              "distinct_cases_by_outcome": {name: len(np.unique(cases[outcome == value]))
                                           for value, name in ((-1, "harm"), (0, "both_wrong"), (1, "help"))},
              "help_vs_harm_auc": {name: roc_auc_score(outcome[useful] == 1, s[useful], sample_weight=weights[useful])
                                   for name, s in (("posterior_margin", features[:, 1]), ("learned_switch", scores))},
              "thresholds_by_fold": thresholds, "methods": summaries, "criteria": checks,
              "learned_switch_passed": all(checks.values())}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, summary in summaries.items():
        print(name, {key: f"{value:.2%}" for key, value in summary["mean_k1_3"].items()})
    print("Distinct cases:", result["distinct_cases_by_outcome"])
    print("Help vs harm AUC:", result["help_vs_harm_auc"])
    print("Checks:", checks, "Passed:", result["learned_switch_passed"])


if __name__ == "__main__":
    main()
