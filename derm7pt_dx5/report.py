# Gom kết quả validation Derm7pt 5 lớp (6 cấu hình × 4 mô hình × 3 seed) và in lại bảng, hình can thiệp cho báo cáo.
#
# Dùng:
#   python derm7pt_dx5/report.py                                   # đọc results/derm7pt_dx5/validation_runs.json
#   python derm7pt_dx5/report.py --export-from derm7pt_dx5/runs/kaggle/derm7pt_dx5   # gom lại từ kết quả thô
#   python derm7pt_dx5/report.py --figure figures/derm7pt_dx5_intervention.png      # vẽ thêm hình can thiệp

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


# cấu hình backbone · trọng số khởi tạo · cỡ ảnh -> tên hiển thị trong bảng và hình
CONFIGS = {
    "efficientnet_b0_299r": "EfficientNet-B0 · ImageNet · 299",
    "efficientnet_b3_299r": "EfficientNet-B3 · ImageNet · 299",
    "resnet50_299r": "ResNet-50 · ImageNet · 299",
    "vit_b16_299r": "ViT-B/16 · ImageNet · 299",
    "efficientnet_b3_isic_299r": "EfficientNet-B3 · ISIC 2019 · 299",
    "efficientnet_b3_isic_512": "EfficientNet-B3 · ISIC 2019 · 512",
}
MODELS = {"blackbox": "Black-box", "cbm": "Joint CBM", "ecbm": "ECBM", "ga_ecbm": "GA-ECBM"}
SEEDS = (42, 123, 2026)
# file tổng hợp công khai (chỉ số theo seed, không có dự đoán từng ca)
RUNS_PATH = Path(__file__).resolve().parents[1] / "results/derm7pt_dx5/validation_runs.json"


def export_runs(raw_dir):
    # Đọc validation.json của 72 lượt, kiểm đúng quy trình, giữ lại chỉ số và đường cong can thiệp.
    runs = []
    for config in CONFIGS:
        for model in MODELS:
            for seed in SEEDS:
                group = f"{model}_{config}_bestf1_paper"
                path = raw_dir / group / f"seed{seed}_e100_acc8" / "validation.json"
                raw = json.loads(path.read_text())
                hp = raw["hyperparameters"]
                metrics = raw["validation_metrics"]
                if (
                    raw["model"] != group
                    or raw["test_evaluated"] is not False
                    or metrics["total_samples"] != 203
                    or raw["selection"]["rule"] != "best_f1"
                    or hp["seed"] != seed
                    or hp["epochs"] != 100
                    or hp["batch_size"] != 64
                    or hp["gradient_accumulation"] != 8
                    or hp["max_train_batches"] is not None
                    or len(raw["history"]) != 100
                ):
                    raise ValueError(f"Lượt chạy không đúng quy trình (model, seed, epoch, batch, quy tắc chọn checkpoint): {path}")
                best_epoch = max(raw["history"], key=lambda row: row["validation"]["f1_macro"])
                if raw["selected_epoch"] != best_epoch["epoch"]:
                    raise ValueError(f"Epoch đã chọn khác epoch đầu tiên có Macro F1 cao nhất: {path}")

                # Runner của Koh đếm epoch từ 0: cộng 1 để mọi mô hình đều đếm từ 1.
                epoch = raw["selected_epoch"] + int(model in ("blackbox", "cbm"))
                run = {
                    "configuration": config,
                    "model": model,
                    "seed": seed,
                    "selected_epoch": epoch,
                    "pretrained_weights": hp["pretrained_weights"],
                    "checkpoint_sha256": raw["checkpoint_sha256"],
                    "validation_metrics": metrics,
                    "last_epoch_validation": raw["selection"]["last_epoch_validation"],
                }
                if "validation_concept_metrics" in raw:
                    run["validation_concept_metrics"] = raw["validation_concept_metrics"]
                    # Mỗi dòng của đường cong gộp mọi tập con cùng số nhóm k. Dự đoán từng ca chỉ giữ trên máy.
                    run["intervention_curve"] = raw["intervention"]["curve"]
                    run["intervention_procedure"] = raw["intervention"]["procedure"]
                runs.append(run)
    return runs


def group_runs(runs):
    # Nhóm theo (cấu hình, mô hình), mỗi nhóm đúng 3 seed theo thứ tự SEEDS.
    grouped = {}
    for config in CONFIGS:
        for model in MODELS:
            group = sorted(
                (row for row in runs if row["configuration"] == config and row["model"] == model),
                key=lambda row: row["seed"],
            )
            if [row["seed"] for row in group] != list(SEEDS):
                raise ValueError(f"Thiếu hoặc thừa seed (cần {SEEDS}) ở {config} / {model}")
            grouped[config, model] = group
    if len(runs) != len(grouped) * len(SEEDS):
        raise ValueError("Cần đúng 72 lượt validation")
    return grouped


def cell(values, scale=1):
    # "mean ± SD" (SD mẫu) qua các seed, nhân scale (100 để ra phần trăm).
    return f"{scale * mean(values):.3f} ± {scale * stdev(values):.3f}"


def prediction_table(grouped):
    # Bảng chẩn đoán: Macro F1 / ROC-AUC của 4 mô hình ở từng cấu hình.
    print("| Backbone · initialization · pixels | " + " | ".join(MODELS.values()) + " |")
    print("|---|---:|---:|---:|---:|")
    for config, title in CONFIGS.items():
        row = [title]
        for model in MODELS:
            metrics = [run["validation_metrics"] for run in grouped[config, model]]
            row.append(" / ".join(cell([record[key] for record in metrics]) for key in ("f1_macro", "roc_auc")))
        print("| " + " | ".join(row) + " |")


def intervention_table(grouped):
    # Bảng can thiệp concept của CBM, ECBM, GA-ECBM: concept F1, acc / lợi / gây hại khi sửa 1–3 nhóm, acc khi sửa cả 7.
    print("| Backbone · initialization · pixels | Model | Concept F1 | Acc. k=1–3 | Help k=1–3 (%) | Harm k=1–3 (%) | Acc. k=7 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for config, title in CONFIGS.items():
        for model in ("cbm", "ecbm", "ga_ecbm"):
            runs = grouped[config, model]
            curves = [run["intervention_curve"] for run in runs]
            concepts = [run["validation_concept_metrics"]["overall_f1_macro_all_defined"] for run in runs]
            early = [
                cell([mean(point[key] for point in curve[1:4]) for curve in curves], scale)
                for key, scale in (("accuracy", 1), ("help", 100), ("harm", 100))
            ]
            row = [title, MODELS[model], cell(concepts), *early, cell([curve[7]["accuracy"] for curve in curves])]
            print("| " + " | ".join(row) + " |")


def plot_interventions(grouped, output):
    # Hình 2×3: accuracy theo số nhóm concept được sửa (k = 0..7), mỗi ô một cấu hình, dải mờ = ± SD.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    styles = {"cbm": ("#1676a1", "--", "s"), "ecbm": ("#bb5617", ":", "^"), "ga_ecbm": ("#107552", "-", "o")}
    figure, axes = plt.subplots(2, 3, figsize=(11.1, 6.1), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.092, right=0.985, bottom=0.135, top=0.815, wspace=0.09, hspace=0.27)
    levels = list(range(8))
    for axis, (config, title) in zip(axes.flat, CONFIGS.items()):
        for model, (color, linestyle, marker) in styles.items():
            curves = [run["intervention_curve"] for run in grouped[config, model]]
            by_level = [[curve[k]["accuracy"] for curve in curves] for k in levels]
            averages = [mean(values) for values in by_level]
            deviations = [stdev(values) for values in by_level]
            axis.plot(levels, averages, color=color, linestyle=linestyle, marker=marker, markersize=3,
                      linewidth=1.6, label=MODELS[model])
            axis.fill_between(levels, [max(0, m - s) for m, s in zip(averages, deviations)],
                              [min(1, m + s) for m, s in zip(averages, deviations)], color=color, alpha=0.12)
        axis.set_title(title, fontsize=10)
        axis.set_xticks(levels)
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", color="#dce2e7", linewidth=0.65)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Derm7pt DX5 · Validation accuracy under concept intervention", y=0.967, fontsize=15)
    figure.supxlabel("Number of verified concept groups", y=0.041)
    figure.supylabel("Class accuracy", x=0.015, y=0.475)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.923), ncol=3, frameon=False)
    figure.savefig(output, dpi=160, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Gom kết quả validation Derm7pt 5 lớp (6 cấu hình × 4 mô hình × 3 seed) và in lại bảng, hình can thiệp cho báo cáo.")
    parser.add_argument("--runs", type=Path, default=RUNS_PATH, help="file JSON tổng hợp (đọc, hoặc ghi khi có --export-from)")
    parser.add_argument("--export-from", type=Path, help="thư mục kết quả thô (mỗi nhóm <model>_<cấu hình>_bestf1_paper/)")
    parser.add_argument("--figure", type=Path, help="ghi hình can thiệp concept ra file này")
    args = parser.parse_args()

    if args.export_from:
        runs = export_runs(args.export_from)
    else:
        runs = json.loads(args.runs.read_text())
    grouped = group_runs(runs)
    if args.export_from:
        args.runs.write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    prediction_table(grouped)
    print()
    intervention_table(grouped)
    if args.figure:
        plot_interventions(grouped, args.figure)


if __name__ == "__main__":
    main()
