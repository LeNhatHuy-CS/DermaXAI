"""Bảng tóm tắt validation (mean ± SD mẫu qua các seed) của một nhóm kết quả."""
import json

import numpy as np

BASE_ROWS = [("Accuracy", lambda r: r["validation_metrics"]["accuracy"]),
             ("Balanced accuracy", lambda r: r["validation_metrics"]["balanced_accuracy"]),
             ("Macro F1", lambda r: r["validation_metrics"]["f1_macro"]),
             ("ROC-AUC macro", lambda r: r["validation_metrics"]["roc_auc"]),
             ("MEL AUC", lambda r: r["validation_metrics"]["melanoma_vs_rest"]["roc_auc"]),
             ("Epoch được chọn", lambda r: r.get("selected_epoch"))]
CONCEPT_ROWS = [("Concept accuracy", lambda r: r["validation_concept_metrics"]["overall_concept_accuracy"]),
                ("Concept Macro F1", lambda r: r["validation_concept_metrics"]["overall_f1_macro_all_defined"]),
                ("Accuracy khi sửa 1–3 nhóm", lambda r: r["intervention"]["accuracy_k1_3"]),
                ("Gây hại khi sửa 1–3 nhóm", lambda r: r["intervention"]["harm_k1_3"]),
                ("Giúp khi sửa 1–3 nhóm", lambda r: r["intervention"]["help_k1_3"]),
                ("Accuracy khi sửa cả 7 nhóm", lambda r: r["intervention"]["accuracy_k7"])]


def mean_sd(values):
    """"mean ± SD" (SD mẫu, ddof = 1); "-" nếu không có giá trị."""
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    return f"{np.mean(values):.4f} ± {np.std(values, ddof=1) if len(values) > 1 else 0:.4f}"


def print_summary(config, has_concepts):
    """In bảng tóm tắt từ các validation.json đã có của config.seeds."""
    runs = {seed: json.loads((config.run_dir(seed) / "validation.json").read_text())
            for seed in config.seeds if (config.run_dir(seed) / "validation.json").exists()}
    print(config.run_group, "| validation 203 ảnh | seed:", list(runs))
    for label, read in BASE_ROWS + (CONCEPT_ROWS if has_concepts else []):
        values = [read(r) for r in runs.values()]
        print(f"  {label:32s} {mean_sd(values):>18s}   từng seed: {[round(v, 4) for v in values if v is not None]}")
