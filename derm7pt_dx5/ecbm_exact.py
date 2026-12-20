#!/usr/bin/env python
"""ECBM chấm bằng liệt kê chính xác 8.640 tổ hợp khái niệm trên Derm7pt 5 lớp (results/derm7pt_dx5/ecbm_exact/PLAN.md).

    python derm7pt_dx5/ecbm_exact.py --split val                          # mọi bộ trọng số, 5 seed
    ALLOW_TEST_SCORING=1 python derm7pt_dx5/ecbm_exact.py --split test --variants w1_1_1

Chạy trên CPU, chỉ suy luận. Năng lượng của ECBM giữ nguyên:
    E(x, c, y) = λ_xy·E_class(x, y) + λ_xc·Σ_g E_g(x, c_g) + λ_cy·E_global(c, y);
p(y | x, c_S) tỉ lệ với tổng exp(−E) trên các tổ hợp c khớp các nhóm đã xác minh.
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dx5  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dx5.backbones import FEATURE_DIM, build_backbone  # noqa: E402
from dx5.data import Derm7ptData, Derm7ptDataset, image_transforms  # noqa: E402
from dx5.metrics import multiclass_metrics, score_interventions  # noqa: E402
from dx5.models.ecbm import ECBM  # noqa: E402
from dx5.schema import CONCEPT_NAMES, CONCEPT_STATES, DX5_INDEX, STATE_COUNTS  # noqa: E402

SEEDS = (42, 123, 2026, 7, 99)
CANDIDATES = {"w1_1_0.01": (1.0, 1.0, 0.01), "w1_1_1": (1.0, 1.0, 1.0), "w1_1_3": (1.0, 1.0, 3.0),
              "w3_1_1": (3.0, 1.0, 1.0)}
SCHEDULE = "official_schedule"                       # (1, 1, 0.01) khi chưa sửa, (0, 0, 3) khi đã sửa
RUNS = HERE / "runs" / "kaggle" / "derm7pt_dx5"
GROUP = "{model}_efficientnet_b3_isic_512_bestf1_paper"
OUT = HERE.parent / "results" / "derm7pt_dx5" / "ecbm_exact"


def int_auc(curve):
    """Diện tích dưới đường độ chính xác theo k = 0..7, chuẩn hoá về [0, 1] (như chương Derm7pt)."""
    acc = [c["accuracy"] for c in curve]
    return sum(a + b for a, b in zip(acc[:-1], acc[1:])) / (2 * (len(acc) - 1))


def split_table(data_root, split):
    """Bảng ảnh của một split. val: như lúc train; test: đọc test_indexes.csv (chỉ khi được phép)."""
    data = Derm7ptData(data_root, verbose=False)
    if split == "val":
        return data.valid_table
    if os.environ.get("ALLOW_TEST_SCORING") != "1":
        raise SystemExit("test: đặt ALLOW_TEST_SCORING=1, chỉ sau khi đã chọn trọng số trên validation")
    meta = pd.read_csv(data.release / "meta" / "meta.csv")
    meta["source_index"] = meta.index
    table = meta.loc[pd.read_csv(data.release / "meta" / "test_indexes.csv")["indexes"]].sort_values("source_index").copy()
    table["split"] = "test"
    files = {str(p.relative_to(data.release)).lower(): p for p in (data.release / "images").rglob("*") if p.is_file()}
    table["image_path"] = [files[f"images/{d}".lower()] for d in table["derm"]]
    table["label"] = table["diagnosis"].map(DX5_INDEX).astype(int)
    return table.reset_index(drop=True)


@torch.no_grad()
def energies(seed, table, cache):
    """E_class [N, 5], tổng E_concept theo tổ hợp [N, J], E_global [J, 5], tổ hợp [J, 7], nhãn, concept thật."""
    model = ECBM(build_backbone("efficientnet_b3", "isic", pretrained=False), FEATURE_DIM["efficientnet_b3"])
    path = RUNS / GROUP.format(model="ecbm") / f"seed{seed}_e100_acc8" / "best.pth"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"])
    model.eval()
    dataset = Derm7ptDataset(table, image_transforms(512)[1])
    if cache.exists():
        features = torch.load(cache)
    else:
        loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
        features = torch.cat([model.extract_features(b["image"]) for b in loader])
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(features, cache)
    labels = torch.as_tensor(dataset.labels).long()
    concepts = torch.as_tensor(dataset.concepts).long()
    profiles = torch.tensor(list(itertools.product(*[range(k) for k in STATE_COUNTS])))          # [8640, 7]
    e_class = model.class_energies(features)
    e_concepts = model.concept_energies(features)
    concept_sum = sum(e[:, profiles[:, g]] for g, e in enumerate(e_concepts))                       # [N, J]
    e_global = torch.cat([model.global_class_energies(profiles[i:i + 2048]) for i in range(0, len(profiles), 2048)])
    return e_class, concept_sum, e_global, profiles, labels, concepts


def posterior(tables, weights, subset):
    """p(y | x, c_S) [N, 5] bằng liệt kê; subset = các nhóm đã xác minh (trạng thái thật)."""
    e_class, concept_sum, e_global, profiles, _, concepts = tables
    a, b, c = weights
    out = []
    for start in range(0, len(e_class), 64):
        logits = -(a * e_class[start:start + 64, None, :] + b * concept_sum[start:start + 64, :, None]
                   + c * e_global[None])                                                           # [B, J, 5]
        if subset:
            g = list(subset)
            agree = (profiles[None, :, g] == concepts[start:start + 64, None, g]).all(-1)          # [B, J]
            logits = logits.masked_fill(~agree[:, :, None], float("-inf"))
        out.append(torch.logsumexp(logits, 1).softmax(-1))
    return torch.cat(out).double().numpy()


def score(tables, variant):
    weights = CANDIDATES.get(variant)
    pick = (lambda subset: (1.0, 1.0, 0.01) if not subset else (0.0, 0.0, 3.0)) if variant == SCHEDULE \
        else (lambda subset: weights)
    labels = tables[4].numpy()
    base = posterior(tables, pick(()), ())
    iv = score_interventions(labels, base, lambda subset: posterior(tables, pick(subset), subset),
                             f"exact enumeration of the 8640 concept profiles, weights {variant}")
    iv.pop("subsets")
    return {"validation_metrics": multiclass_metrics(labels, base), "intervention": iv,
            "intervention_auc": int_auc(iv["curve"])}


def reference(model, seed, split):
    """Kết quả đã có của một mô hình (validation.json / test.json)."""
    name = "validation" if split == "val" else "test"
    j = json.loads((RUNS / GROUP.format(model=model) / f"seed{seed}_e100_acc8" / f"{name}.json").read_text())
    m = j["validation_metrics" if split == "val" else "test_metrics"]
    iv = j["intervention"]
    return {"f1": m["f1_macro"], "auc": m["roc_auc"], "int_auc": int_auc(iv["curve"]), "harm": iv["harm_k1_3"],
            "help": iv["help_k1_3"], "acc7": iv["accuracy_k7"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--variants", default=",".join(list(CANDIDATES) + [SCHEDULE]))
    parser.add_argument("--data", default=str(HERE.parent / "Derm7pt"))
    args = parser.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    table = split_table(args.data, args.split)
    variants = args.variants.split(",")
    rows = {v: [] for v in variants}
    for seed in SEEDS:
        tables = energies(seed, table, HERE / "runs" / "ecbm_exact" / f"features_{args.split}_s{seed}.pt")
        for v in variants:
            r = score(tables, v)
            OUT.joinpath("runs").mkdir(parents=True, exist_ok=True)
            (OUT / "runs" / f"ecbm_exact_{args.split}_{v}_s{seed}.json").write_text(json.dumps(r, indent=1))
            iv, m = r["intervention"], r["validation_metrics"]
            rows[v].append({"f1": m["f1_macro"], "auc": m["roc_auc"], "int_auc": r["intervention_auc"],
                            "harm": iv["harm_k1_3"], "help": iv["help_k1_3"], "acc7": iv["accuracy_k7"]})
            print(f"seed {seed} {v}: int AUC {r['intervention_auc']:.4f}, harm k1-3 {100 * iv['harm_k1_3']:.2f} %", flush=True)
    for model, label in (("ga_ecbm", "GA-ECBM (đã có)"), ("ecbm", "ECBM gốc (đã có)")):
        rows[label] = [reference(model, s, args.split) for s in SEEDS]
    keys = (("f1", "Macro F1", 3), ("auc", "ROC-AUC", 3), ("int_auc", "AUC can thiệp", 4), ("harm", "Gây hại k1–3 %", 2),
            ("help", "Sửa đúng k1–3 %", 2), ("acc7", "Acc. k = 7", 3))
    lines = [f"# ECBM chấm bằng liệt kê chính xác, Derm7pt 5 lớp, {args.split}", "",
             "Kế hoạch: PLAN.md. Trung bình ± độ lệch chuẩn 5 seed (42, 123, 2026, 7, 99). Macro F1, ROC-AUC khi chưa "
             "can thiệp; gây hại / sửa đúng: % trên toàn bộ ca, trung bình k = 1–3.", "",
             "| Mô hình | " + " | ".join(k[1] for k in keys) + " | AUC can thiệp từng seed |", "|---|" + "---|" * (len(keys) + 1)]
    for name, per in rows.items():
        cells = []
        for k, _, d in keys:
            v = np.array([p[k] for p in per]) * (100 if k in ("harm", "help") else 1)
            cells.append(f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}")
        label = name if "đã có" in name else f"ECBM exact {name}"
        lines.append(f"| {label} | " + " | ".join(cells) + " | " + ", ".join(f"{p['int_auc']:.4f}" for p in per) + " |")
    cands = [(np.mean([p["int_auc"] for p in rows[v]]), v) for v in variants if v in CANDIDATES]
    if args.split == "val" and cands:
        best = max(cands)
        lines += ["", f"Bộ trọng số có AUC can thiệp validation trung bình cao nhất: **{best[1]}** ({best[0]:.4f})."]
    (OUT / f"ecbm_exact_{args.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
