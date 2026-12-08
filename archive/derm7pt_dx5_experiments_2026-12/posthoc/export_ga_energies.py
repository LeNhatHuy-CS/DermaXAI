#!/usr/bin/env python
"""Xuất năng lượng GA-ECBM (B3-ISIC 512, checkpoint theo Macro F1 val) của 203 ca validation Derm7pt dx5 để chọn nhóm
concept cần xác minh (~/Desktop/GA-ECBM/posthoc_cub/select_groups2.py). Chỉ validation; đặc trưng lấy từ cache của
run_posthoc.py, không đọc tập test.

    .venv/bin/python derm7pt_dx5/posthoc/export_ga_energies.py

Lưu runs/posthoc_cache/ga_ecbm_energies_seed{seed}.pt (thư mục runs/ đã gitignore). Trước khi lưu, kiểm công thức posterior
dạng "prior + Σ_{g∈S} log p(c_g = giá trị thật | y, x)" khớp model.posterior_from_energies ở mọi tập con ≤ 3 nhóm.
"""
import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_posthoc as rp  # noqa: E402  (kéo theo dx5, đường dẫn và hàm load có kiểm sha256)
import torch  # noqa: E402

SEEDS = (42, 123, 2026)


def main():
    trainer_cache = {}
    for seed in SEEDS:
        model, saved, _, _ = rp.load("ga_ecbm", seed, torch.device("cpu"), trainer_cache)
        with torch.no_grad():
            features, labels, values = saved["features"], saved["labels"], saved["concepts"]
            e_class = model.class_energies(features)
            e_concepts = model.concept_energies(features)
            n_groups = len(e_concepts)
            gate = model.gate(torch.arange(n_groups + 1))
            terms = [-e[:, None, :] + t[None] for e, t in zip(e_concepts, model.theta)]       # [N, C, K_g]
            free = [torch.logsumexp(t, -1) for t in terms]
            lpg = [t - f[..., None] for t, f in zip(terms, free)]                               # log p(c_g | y, x)
            base = model.label_bias[None] + sum(free)
            worst = 0.0
            for k in range(4):
                for subset in itertools.combinations(range(n_groups), k):
                    mask = torch.zeros(len(labels), n_groups, dtype=torch.bool)
                    mask[:, list(subset)] = True
                    ref, _ = model.posterior_from_energies(e_class, e_concepts, mask, values,
                                                           gate[k].expand(len(labels)))
                    mine = -gate[k] * e_class + base
                    for g in subset:
                        mine = mine + lpg[g].gather(2, values[:, None, g:g + 1].expand(-1, e_class.shape[1], 1))[..., 0]
                    worst = max(worst, float((mine.log_softmax(-1) - ref).abs().max()))
            assert worst < 1e-4, worst
        out = {"e_class": e_class, "base": base, "lpg": lpg, "gate": gate, "labels": labels, "values": values,
               "e_concepts": e_concepts, "theta": [t.detach().clone() for t in model.theta],
               "label_bias": model.label_bias.detach().clone(), "checkpoint_sha256": saved["checkpoint_sha256"]}
        torch.save(out, rp.CACHE / f"ga_ecbm_energies_seed{seed}.pt")
        k0 = float(((-e_class + base).argmax(1) == labels).float().mean())
        print(f"seed {seed}: lệch tối đa so với posterior gốc {worst:.1e}; độ chính xác k0 {k0:.4f}; "
              f"cổng w(0..7) {[round(float(w), 3) for w in gate]}", flush=True)


if __name__ == "__main__":
    main()
