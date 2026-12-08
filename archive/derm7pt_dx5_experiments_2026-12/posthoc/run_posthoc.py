#!/usr/bin/env python
"""Chấm hậu kiểm ECBM / GA-ECBM trên checkpoint B3-ISIC 512 có sẵn, chỉ validation (xem PLAN.md, ghi trước khi chạy).

    python derm7pt_dx5/posthoc/run_posthoc.py                 # đủ 3 seed, mọi biến thể
    python derm7pt_dx5/posthoc/run_posthoc.py --seeds 42 --ecbm-variants official keep_image

1. Trích đặc trưng backbone của 203 ca validation một lần cho mỗi checkpoint (MPS / CUDA / CPU), lưu ở
   derm7pt_dx5/runs/posthoc_cache/ (gitignore: suy ra từ ảnh Derm7pt).
2. Chấm các biến thể trên CPU từ đặc trưng đó; kiểm khớp official / posterior với validation.json trước.
Kết quả: derm7pt_dx5/posthoc/results/val_posthoc.json (chỉ số tổng hợp, không có dự đoán từng ca).
Tập test không được đọc (dx5.data chỉ nạp train và valid).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import dx5  # noqa: E402,F401  (biến môi trường MPS / CUDA trước khi import torch)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dx5.config import RunConfig  # noqa: E402
from dx5.metrics import concept_metrics, multiclass_metrics, score_interventions  # noqa: E402
from dx5.models.ecbm import (INFERENCE_BATCH, INFERENCE_SETTINGS, INTERVENTION_WEIGHTS, MAX_INFERENCE_STEPS,  # noqa: E402
                             first_round, merge, official_intervention)
from dx5.runtime import get_device  # noqa: E402
from dx5.schema import CONCEPT_NAMES, STATE_COUNTS  # noqa: E402
from dx5.trainers import make_trainer  # noqa: E402
from dx5.trainers.ecbm import extract  # noqa: E402
from exact import concept_energy_sum, ecbm_table, enumerate_combos, exact_posterior  # noqa: E402

REPO = HERE.parents[1]
RESULTS = REPO / "notebooks" / "results" / "derm7pt_dx5"
CACHE = REPO / "derm7pt_dx5" / "runs" / "posthoc_cache"
OUTPUT = HERE / "results" / "val_posthoc.json"
GROUP = {"ecbm": "ecbm_efficientnet_b3_isic_512_bestf1_paper", "ga_ecbm": "ga_ecbm_efficientnet_b3_isic_512_bestf1_paper",
         "ga_ecbm_pert": "ga_ecbm_pert_efficientnet_b3_isic_512_bestf1_paper",   # GA, ba loss thêm trên concept xáo trộn
         # lượt 2: GA dùng bảng MLP của ECBM (chuẩn hoá hàng), không cổng; nạp vào mô hình ECBM (PLAN_image_weight.md)
         "ga_ecbm_mlprn_pert": "ga_ecbm_mlprn_pert_efficientnet_b3_isic_512_bestf1_paper"}
UNUSED_IN_MLP_TABLE = {"label_bias", "gate_steps"} | {f"theta.{g}" for g in range(7)}
KEEP_IMAGE_WEIGHTS = (1.0, 1.0, 3.0)
ECBM_VARIANTS = ("official", "keep_image", "exact_raw_111", "rownorm_111", "rownorm_113", "rownorm_a070",
                 "rownorm_a050")
EXACT = {"exact_raw_111": (False, (1.0, 1.0, 1.0)), "rownorm_111": (True, (1.0, 1.0, 1.0)),
         "rownorm_113": (True, (1.0, 1.0, 3.0)),
         "rownorm_a070": (True, (0.7, 1.0, 1.0)), "rownorm_a050": (True, (0.5, 1.0, 1.0))}   # PLAN_image_weight.md
MLP_TABLE_VARIANTS = ("rownorm_111", "rownorm_a070", "rownorm_a050")
GA_VARIANTS = ("posterior", "gate_off")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(model_name, seed, device, trainer_cache):
    """Mô hình (CPU, eval) + đặc trưng validation đã trích (từ cache hoặc trích mới) + validation.json gốc."""
    run = RESULTS / GROUP[model_name] / f"seed{seed}_e100_acc8"
    reference = json.loads((run / "validation.json").read_text())
    checkpoint = run / "best.pth"
    digest = sha256(checkpoint)
    if digest != reference["checkpoint_sha256"]:
        raise SystemExit(f"{checkpoint}: sha256 {digest[:12]} khác validation.json")
    extra = {"concept_targets": "perturbed"} if model_name == "ga_ecbm_pert" else {}
    base_model = "ecbm" if model_name == "ga_ecbm_mlprn_pert" else model_name.replace("_pert", "")
    config = RunConfig(model=base_model, **extra, backbone="efficientnet_b3", init="isic", image_size=512, seeds=(seed,),
                       data_root=str(REPO / "Derm7pt"), isic_weights=str(REPO / "weights" / "isic2019" / "best.pth"),
                       device=str(device))
    if model_name not in trainer_cache:
        data = next(iter(trainer_cache.values())).data if trainer_cache else None
        trainer_cache[model_name] = make_trainer(config, data)
    trainer = trainer_cache[model_name]
    model = trainer.build_model(pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    if model_name == "ga_ecbm_mlprn_pert":     # θ, b_y, cổng có trong checkpoint nhưng bảng MLP không dùng
        assert UNUSED_IN_MLP_TABLE <= set(state), sorted(UNUSED_IN_MLP_TABLE - set(state))
        state = {k: v for k, v in state.items() if k not in UNUSED_IN_MLP_TABLE}
    model.load_state_dict(state)
    model.eval()
    cache = CACHE / f"{model_name}_seed{seed}.pt"
    if cache.exists() and torch.load(cache, weights_only=False)["checkpoint_sha256"] == digest:
        saved = torch.load(cache, weights_only=False)
    else:
        _, valid_loader = trainer.make_loaders(device)
        start = time.time()
        features, labels, concepts = extract(model.to(device), valid_loader, device)
        saved = {"features": features, "labels": labels, "concepts": concepts, "checkpoint_sha256": digest,
                 "device": str(device), "seconds": time.time() - start}
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.save(saved, cache)
        print(f"  trích đặc trưng {model_name} seed {seed}: {saved['seconds']:.0f} s trên {device}", flush=True)
    model.cpu().eval()
    return model, saved, reference, trainer.data.train_observed_states


def summarize(labels, probabilities, concepts_np, concept_pred, observed, intervention):
    """Chỉ số k = 0, concept và tóm tắt can thiệp (bỏ bảng từng tập con cho gọn)."""
    m = multiclass_metrics(labels, probabilities)
    curve = intervention["curve"]
    acc0 = curve[0]["accuracy"]
    out = {
        "k0": {k: m[k] for k in ("accuracy", "f1_macro", "roc_auc")} | {"melanoma_auc": m["melanoma_vs_rest"]["roc_auc"]},
        "concept": None,
        "intervention": {k: v for k, v in intervention.items() if k not in ("subsets", "curve")},
        "curve": [{k: c.get(k) for k in ("m", "accuracy", "f1_macro", "roc_auc", "help", "harm",
                                          "unverified_concept_accuracy")} for c in curve],
    }
    out["intervention"]["net_k1_3"] = intervention["help_k1_3"] - intervention["harm_k1_3"]
    out["intervention"]["harm_k1_3_of_correct"] = intervention["harm_k1_3"] / acc0
    out["intervention"]["acc_k7_minus_k0"] = curve[-1]["accuracy"] - acc0
    if concept_pred is not None:
        c = concept_metrics(concepts_np, concept_pred, observed)
        out["concept"] = {"accuracy": c["overall_concept_accuracy"], "f1_macro": c["overall_f1_macro_all_defined"]}
    out["predictions_k0"] = np.asarray(probabilities).argmax(1).tolist()       # chỉ để kiểm khớp, không lưu ra file
    return out


def unverified_accuracy(p_concepts, concepts_np, subset):
    groups = [g for g in range(len(STATE_COUNTS)) if g not in subset]
    if not groups:
        return None
    return float(np.mean([(np.asarray(p_concepts[g]).argmax(1) == concepts_np[:, g]).mean() for g in groups]))


def score_ecbm(model, saved, observed, variant):
    features, labels, concepts_true = saved["features"], saved["labels"], saved["concepts"]
    concepts_np = concepts_true.numpy()
    unverified = {}

    def extra(subset, _):
        return {"unverified_concept_accuracy": unverified.get(subset)}

    if variant in ("official", "keep_image"):
        weights = INTERVENTION_WEIGHTS if variant == "official" else KEEP_IMAGE_WEIGHTS
        rounds = first_round(model, features, MAX_INFERENCE_STEPS)
        merged = merge(rounds)
        probabilities = merged["class_probabilities"]
        concept_pred = np.stack([p.argmax(1) for p in merged["concept_probabilities"]], axis=1)
        unverified[()] = unverified_accuracy(merged["concept_probabilities"], concepts_np, ())

        def intervene(subset):
            outputs = []
            for index, start in enumerate(range(0, len(features), INFERENCE_BATCH)):
                clamp = {g: concepts_true[start:start + INFERENCE_BATCH, g] for g in subset}
                outputs.append(official_intervention(model, features[start:start + INFERENCE_BATCH], rounds[index],
                                                     clamp, weights, max_steps=MAX_INFERENCE_STEPS,
                                                     **INFERENCE_SETTINGS))
            result = merge(outputs)
            unverified[subset] = unverified_accuracy(result["concept_probabilities"], concepts_np, subset)
            return result["class_probabilities"]

        procedure = f"official gradient inference; round 2 weights {weights}"
    else:
        row_normalize, weights = EXACT[variant]
        combos = enumerate_combos(STATE_COUNTS)
        with torch.no_grad():
            e_class = model.class_energies(features).double()
            e_concepts = [e.double() for e in model.concept_energies(features)]
        table = ecbm_table(model, combos, row_normalize)
        concept_sum = concept_energy_sum(e_concepts, combos)

        def posterior(subset):
            log_p, p_c = exact_posterior(e_class, concept_sum, table, combos, weights, subset, concepts_true,
                                         STATE_COUNTS)
            unverified[subset] = unverified_accuracy([p.numpy() for p in p_c], concepts_np, subset)
            return log_p.exp().numpy(), p_c

        probabilities, p_c0 = posterior(())
        concept_pred = np.stack([p.argmax(1).numpy() for p in p_c0], 1)

        def intervene(subset):
            return posterior(subset)[0]

        procedure = (f"exact posterior over 8640 concept combinations, weights {weights}, "
                     f"E_global {'row-normalised log p(y|c)' if row_normalize else 'raw'}")
    intervention = score_interventions(labels, probabilities, intervene, procedure, extra)
    return summarize(labels, probabilities, concepts_np, concept_pred, observed, intervention)


def score_ga(model, saved, observed, variant):
    features, labels, concepts_true = saved["features"], saved["labels"], saved["concepts"]
    concepts_np = concepts_true.numpy()
    groups = len(CONCEPT_NAMES)
    with torch.no_grad():
        e_class = model.class_energies(features)
        e_concepts = model.concept_energies(features)
        gate = model.gate(torch.arange(groups + 1)) if variant == "posterior" else torch.ones(groups + 1)
        log_p_y, p_concepts = model.posterior_from_energies(e_class, e_concepts)
    probabilities = log_p_y.exp().double().numpy()
    concept_pred = np.stack([p.argmax(1).numpy() for p in p_concepts], 1)
    unverified = {(): unverified_accuracy([p.numpy() for p in p_concepts], concepts_np, ())}

    @torch.no_grad()
    def intervene(subset):
        mask = torch.zeros(len(labels), groups, dtype=torch.bool)
        mask[:, list(subset)] = True
        log_p, p_c = model.posterior_from_energies(e_class, e_concepts, mask, concepts_true,
                                                   gate[len(subset)].expand(len(labels)))
        unverified[subset] = unverified_accuracy([p.numpy() for p in p_c], concepts_np, subset)
        return log_p.exp().double().numpy()

    def extra(subset, _):
        return {"unverified_concept_accuracy": unverified.get(subset)}

    intervention = score_interventions(labels, probabilities, intervene, f"GA posterior, gate {variant}", extra)
    return summarize(labels, probabilities, concepts_np, concept_pred, observed, intervention)


def recheck(result, reference):
    """Kiểm khớp với validation.json (Kaggle): ngưỡng trong PLAN.md."""
    ref_pred = np.array([p["y_pred"] for p in reference["validation_predictions"]])
    agreement = float((np.array(result["predictions_k0"]) == ref_pred).mean())
    ref = reference["validation_metrics"]
    d_f1 = abs(result["k0"]["f1_macro"] - ref["f1_macro"])
    d_auc = abs(result["k0"]["roc_auc"] - ref["roc_auc"])
    d_int = abs(result["intervention"]["accuracy_k1_3"] - reference["intervention"]["accuracy_k1_3"])
    passed = agreement >= 0.995 and d_f1 <= 0.005 and d_auc <= 0.005 and d_int <= 0.01
    return {"passed": bool(passed), "prediction_agreement": agreement, "abs_diff_f1": d_f1, "abs_diff_auc": d_auc,
            "abs_diff_accuracy_k1_3": d_int}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--ecbm-variants", nargs="*", default=list(ECBM_VARIANTS), choices=ECBM_VARIANTS)
    parser.add_argument("--ga-variants", nargs="*", default=list(GA_VARIANTS), choices=GA_VARIANTS)
    parser.add_argument("--mlp-table-variants", nargs="*", default=list(MLP_TABLE_VARIANTS), choices=MLP_TABLE_VARIANTS)
    parser.add_argument("--models", nargs="+", default=["ga_ecbm", "ecbm"], choices=list(GROUP))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)
    device = get_device(args.device)
    output = Path(args.output)
    results = json.loads(output.read_text()) if output.exists() else {}
    trainers = {}
    for model_name in args.models:
        variants, scorer = ((args.ecbm_variants, score_ecbm) if model_name == "ecbm" else
                            (args.mlp_table_variants, score_ecbm) if model_name == "ga_ecbm_mlprn_pert" else
                            (args.ga_variants, score_ga))
        for seed in args.seeds:
            if not variants:
                continue
            model, saved, reference, observed = load(model_name, seed, device, trainers)
            for variant in variants:
                start = time.time()
                result = scorer(model, saved, observed, variant)
                if variant in ("official", "posterior") or (model_name == "ga_ecbm_mlprn_pert" and variant == "rownorm_111"):
                    result["recheck"] = recheck(result, reference)
                result.pop("predictions_k0")
                result["seconds"] = time.time() - start
                results.setdefault(f"{model_name}/{variant}", {})[str(seed)] = result
                iv = result["intervention"]
                print(f"{model_name:12s} {variant:13s} seed {seed:4d} | F1 {result['k0']['f1_macro']:.4f} "
                      f"AUC {result['k0']['roc_auc']:.4f} | 1–3: acc {iv['accuracy_k1_3']:.4f} "
                      f"help {iv['help_k1_3']:.2%} harm {iv['harm_k1_3']:.2%} | k7−k0 {iv['acc_k7_minus_k0']:+.4f}"
                      + (f" | recheck {'OK' if result['recheck']['passed'] else 'FAIL'} "
                         f"({result['recheck']['prediction_agreement']:.3f})" if "recheck" in result else "")
                      + f" | {result['seconds']:.0f} s", flush=True)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
