"""Chỉ số đánh giá: chẩn đoán 5 lớp, concept 7 nhóm, can thiệp concept và bản ghi dự đoán từng ca."""
from itertools import combinations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score

from .schema import CONCEPT_NAMES, DX5_CLASSES, MEL, STATE_COUNTS


def _auc(y, score):
    """ROC-AUC nhị phân; None nếu chỉ có một lớp."""
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None


def multiclass_metrics(y_true, probabilities):
    """Chỉ số ở quyết định argmax; ROC-AUC là trung bình macro của các AUC một-lớp-với-phần-còn-lại.
    Kèm chỉ số từng lớp, melanoma-với-phần-còn-lại và ma trận nhầm lẫn."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    y_pred = probabilities.argmax(1)
    labels = list(range(probabilities.shape[1]))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class, aucs = {}, []
    for index, name in enumerate(DX5_CLASSES[:len(labels)]):
        truth, predicted = y_true == index, y_pred == index
        auc = _auc(truth.astype(int), probabilities[:, index])
        aucs.append(auc)
        per_class[name] = {"support": int(truth.sum()), "predicted": int(predicted.sum()),
                           "recall": float((truth & predicted).sum() / max(truth.sum(), 1)),
                           "precision": float((truth & predicted).sum() / max(predicted.sum(), 1)),
                           "f1": float(f1[index]), "roc_auc_ovr": auc}
    melanoma, called = y_true == MEL, y_pred == MEL
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(np.mean(f1)),
        "roc_auc": float(np.mean([a for a in aucs if a is not None])),
        "per_class": per_class,
        "melanoma_vs_rest": {"roc_auc": aucs[MEL], "sensitivity": per_class["MEL"]["recall"],
                             "specificity": float((~melanoma & ~called).sum() / max((~melanoma).sum(), 1)),
                             "f1": per_class["MEL"]["f1"]},
        "confusion_matrix": {"rows_true_cols_pred": list(DX5_CLASSES[:len(labels)]),
                             "counts": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
        "total_samples": int(len(y_true)),
    }


def concept_metrics(concepts_true, concepts_pred, train_observed_states):
    """Accuracy và Macro F1 của từng nhóm concept (trên mọi trạng thái và trên trạng thái có trong train), rồi lấy
    trung bình qua 7 nhóm. concepts_true / concepts_pred: mảng [N, 7] chỉ số trạng thái.
    train_observed_states: {nhóm: chỉ số trạng thái có trong train} (Derm7ptData.train_observed_states)."""
    per_concept = {}
    profile_correct = np.ones(len(concepts_true), dtype=bool)
    for group, name in enumerate(CONCEPT_NAMES):
        y_true, y_pred = np.asarray(concepts_true[:, group]).astype(int), np.asarray(concepts_pred[:, group]).astype(int)
        profile_correct &= y_true == y_pred
        all_labels = list(range(STATE_COUNTS[group]))
        observed = train_observed_states[name]
        per_concept[name] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro_all_defined": float(f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)),
            "balanced_accuracy_all_defined": float(recall_score(y_true, y_pred, labels=all_labels, average="macro",
                                                                zero_division=0)),
            "num_states_all": STATE_COUNTS[group],
            "support": np.bincount(y_true, minlength=STATE_COUNTS[group]).astype(int).tolist(),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=all_labels).astype(int).tolist(),
            "per_state_f1": f1_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0).astype(float).tolist(),
            "f1_macro_train_observed": float(f1_score(y_true, y_pred, labels=observed, average="macro", zero_division=0)),
            "balanced_accuracy_train_observed": float(recall_score(y_true, y_pred, labels=observed, average="macro",
                                                                   zero_division=0)),
            "num_states_train_observed": len(observed),
        }
    count = len(per_concept)
    return {
        "overall_concept_accuracy": float(sum(v["accuracy"] for v in per_concept.values()) / count),
        "overall_f1_macro_all_defined": float(sum(v["f1_macro_all_defined"] for v in per_concept.values()) / count),
        "exact_match_accuracy": float(profile_correct.mean()),
        "per_concept": per_concept,
        "overall_f1_macro_train_observed": float(sum(v["f1_macro_train_observed"] for v in per_concept.values()) / count),
    }


def intervention_row(labels, base_correct, probabilities, subset, extra=None):
    """Kết quả của một tập nhóm được sửa, chấm ở argmax. help / harm = tỉ lệ ca sai -> đúng / đúng -> sai so với k = 0."""
    metrics = multiclass_metrics(labels, probabilities)
    right = np.asarray(probabilities).argmax(1) == labels
    return {"groups": [CONCEPT_NAMES[g] for g in subset], "m": len(subset),
            "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
            "f1_macro": metrics["f1_macro"], "roc_auc": metrics["roc_auc"],
            "melanoma_auc": metrics["melanoma_vs_rest"]["roc_auc"],
            "melanoma_sensitivity": metrics["melanoma_vs_rest"]["sensitivity"],
            "help": float((~base_correct & right).mean()), "harm": float((base_correct & ~right).mean()),
            **(extra or {})}


def score_interventions(labels, base_probabilities, intervene, procedure, extra=None):
    """Chấm mọi tập con của 7 nhóm (128 tập, kể cả tập rỗng).

    intervene(subset) trả về xác suất [N, 5] sau khi sửa đúng các nhóm trong subset; k = 0 là mô hình chưa can thiệp.
    extra(subset, probabilities) (tuỳ chọn) thêm trường riêng của mô hình vào từng dòng.
    Đường cong: trung bình mọi tập con cùng kích thước k; tóm tắt k = 1–3 (trung bình đều ba mức) và k = 7."""
    labels = np.asarray(labels).astype(int)
    base_correct = np.asarray(base_probabilities).argmax(1) == labels
    groups = len(CONCEPT_NAMES)
    rows, curve = [], []
    for size in range(groups + 1):
        level = []
        for subset in combinations(range(groups), size):
            probabilities = base_probabilities if size == 0 else intervene(subset)
            level.append(intervention_row(labels, base_correct, probabilities, subset,
                                          extra(subset, probabilities) if extra else None))
        rows.extend(level)
        keys = [k for k, v in level[0].items() if k not in ("groups", "m")]
        curve.append({"m": size, "num_subsets": len(level),
                      **{k: (float(np.mean([r[k] for r in level if r[k] is not None]))
                             if any(r[k] is not None for r in level) else None) for k in keys}})
    early = curve[1:4]
    summary = {f"{key}_k1_3": float(np.mean([e[key] for e in early]))
               for key in ("accuracy", "f1_macro", "roc_auc", "melanoma_auc", "help", "harm")}
    summary.update({f"{key}_k7": curve[-1][key] for key in ("accuracy", "f1_macro", "roc_auc", "melanoma_auc",
                                                             "help", "harm")})
    return {"procedure": procedure, "decision": "argmax over the five classes",
            "help_harm": "share of all validation cases turned wrong->correct / correct->wrong relative to k = 0",
            "curve": curve, **summary, "subsets": rows}


def prediction_records(table, probabilities, concept_outputs=None):
    """Bản ghi từng ca: nhãn thật, dự đoán, xác suất 5 lớp; kèm concept thật / dự đoán nếu mô hình có concept."""
    probabilities = np.asarray(probabilities, dtype=float)
    records = []
    for index, (_, row) in enumerate(table.iterrows()):
        records.append({
            "case_num": int(row["case_num"]), "source_index": int(row["source_index"]), "split": str(row["split"]),
            "diagnosis": str(row["diagnosis"]), "y_true": int(row["label"]), "y_pred": int(probabilities[index].argmax()),
            "probabilities": probabilities[index].tolist(),
        })
        if concept_outputs is not None:
            records[-1].update({
                "concept_true": {c: int(concept_outputs["true"][c][index]) for c in CONCEPT_NAMES},
                "concept_pred": {c: int(concept_outputs["pred"][c][index]) for c in CONCEPT_NAMES},
                "concept_probabilities": {c: np.asarray(concept_outputs["probabilities"][c][index]).tolist()
                                          for c in CONCEPT_NAMES},
            })
    return records


def concept_record(concepts_np, concept_pred, probabilities):
    """Gom concept thật [N, 7], dự đoán [N, 7] và xác suất từng nhóm thành dạng prediction_records cần."""
    return {"true": {c: concepts_np[:, i] for i, c in enumerate(CONCEPT_NAMES)},
            "pred": {c: concept_pred[:, i] for i, c in enumerate(CONCEPT_NAMES)},
            "probabilities": {c: probabilities[i] for i, c in enumerate(CONCEPT_NAMES)}}
