# Derm7pt DX5: experiments not kept (November–December 2026)

This folder keeps, unchanged, the experiments that were run on Derm7pt five classes and were **not** kept in the final
code. The final code in [`derm7pt_dx5/`](../../derm7pt_dx5) contains only the four models of the thesis (Black-box,
Joint CBM, ECBM, GA-ECBM with its learned gate `w(k)`). Nothing here is needed to train, score or report them.

Every plan file (`PLAN_*.md`) was written before its run and ends with the outcome. Results are on the validation
split unless a file says otherwise.

| Path | Content |
|---|---|
| `posthoc/` | post-hoc analyses on saved energies (exact ECBM inference, gates read from concepts, update gates, conditioning, additive tables vs an Explainable Boosting Machine, concept-only baseline), their plans and aggregate results (`posthoc/results/`) |
| `notebooks/` | standalone Kaggle notebooks of the GA-ECBM variants (concept-loss rounds, model soup, clean `L_xc`, no-gate, ACC-style baseline, gate variants) |
| `notebooks_old_train/` | earlier copies of the four training notebooks (before ViT support); the current ones are in `derm7pt_dx5/notebooks/` |
| `tests/` | unit tests of the removed options (`--concept-targets`, post-hoc exact inference) |
| `plan_derm7pt_dx5_stages.md` | order of the backbone / resolution runs (26/11/2026) |
| `posthoc_cache/` | cached energies of the post-hoc scripts (local only, not in Git) |

The removed command-line options (`--stop-gradient`, `--extra-loss-weight`, `--concept-targets`, `--no-gate`,
`--corrections-only`, `--gate-off`, `--legacy-image-gate`) exist in commit `f567d3f` of this repository.
