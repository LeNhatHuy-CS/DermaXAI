"""Export Derm7pt DX5 validation aggregates and regenerate publication tables."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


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
RUNS_PATH = Path(__file__).resolve().parents[1] / "results/derm7pt_dx5/validation_runs.json"


def export_runs(raw_dir):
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
                    raise ValueError(f"Unexpected run protocol in {path}")
                best_epoch = max(raw["history"], key=lambda row: row["validation"]["f1_macro"])
                if raw["selected_epoch"] != best_epoch["epoch"]:
                    raise ValueError(f"Selected epoch differs from the first Macro F1 maximum in {path}")

                # Koh's runners count from epoch 0. Report all selected epochs from 1.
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
                    # Each row aggregates all subsets of a given size. Case-level outputs stay local.
                    run["intervention_curve"] = raw["intervention"]["curve"]
                    run["intervention_procedure"] = raw["intervention"]["procedure"]
                runs.append(run)
    return runs


def group_runs(runs):
    grouped = {}
    for config in CONFIGS:
        for model in MODELS:
            group = sorted(
                (row for row in runs if row["configuration"] == config and row["model"] == model),
                key=lambda row: row["seed"],
            )
            if [row["seed"] for row in group] != list(SEEDS):
                raise ValueError(f"Expected seeds {SEEDS} for {config} / {model}")
            grouped[config, model] = group
    if len(runs) != len(grouped) * len(SEEDS):
        raise ValueError("Expected exactly 72 validation runs")
    return grouped


def cell(values, scale=1):
    return f"{scale * mean(values):.3f} ± {scale * stdev(values):.3f}"


def prediction_table(grouped):
    print("| Backbone · initialization · pixels | " + " | ".join(MODELS.values()) + " |")
    print("|---|---:|---:|---:|---:|")
    for config, title in CONFIGS.items():
        row = [title]
        for model in MODELS:
            metrics = [run["validation_metrics"] for run in grouped[config, model]]
            row.append(" / ".join(cell([record[key] for record in metrics]) for key in ("f1_macro", "roc_auc")))
        print("| " + " | ".join(row) + " |")


def intervention_table(grouped):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS_PATH, help="Path of the aggregate JSON")
    parser.add_argument("--export-from", type=Path, help="Directory containing raw DX5 run groups")
    parser.add_argument("--figure", type=Path, help="Write the intervention figure to this path")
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
