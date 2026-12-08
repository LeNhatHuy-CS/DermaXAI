# Derm7pt DX5 — Five-Class Lesion Classification

This experiment compares **Black-box**, **Joint CBM**, **ECBM**, and **GA-ECBM** across six backbone configurations on
the five-class version of Derm7pt. It uses the official training and validation splits of 413 and 203 cases. The
[main README](../README.md#derm7pt-five-classes) reports classification results. All results reported here use the validation split.

## Installation

From the repository root, install the DX5 dependencies in a clean Python environment:

```bash
python -m pip install -r derm7pt_dx5/requirements.txt
```

The reported runs used NVIDIA Tesla T4 GPUs on Kaggle (PyTorch 2.11.0 and torchvision 0.26.0, CUDA 13.0).
Locally, `--device auto` (the default) uses CUDA when available, otherwise Apple MPS, otherwise the CPU; `--device
cuda:1`, `mps` or `cpu` forces one. Downloading pretrained weights requires network access on the first run. Install
the [root requirements](../requirements.txt) as well to regenerate the figure.

## Dataset preparation

Download [Derm7pt](https://derm.cs.sfu.ca/) and put `release_v0/` with `images/` and `meta/` under `Derm7pt/` in this repository (ignored by Git),
or point `--data-root` to the directory containing `release_v0/`. The runner verifies the metadata and split file hashes.
On Kaggle, attach your copy of the dataset and use the default `DATA_ROOT = "/kaggle/input"`.

- **Classes.** BCC (basal cell carcinoma), NEV (nevus), MEL (melanoma), MISC (miscellaneous), and SK (seborrheic keratosis).
  The mapping follows `Derm7PtDatasetGroupInfrequent` in the [dataset authors' code](https://github.com/jeremykawahara/derm7pt).
- **Concepts.** Pigment network, streaks, pigmentation, regression structures, dots and globules, blue-whitish veil,
  and vascular structures. The seven categorical groups contain 28 states in total.
- **Image preprocessing.** Each complete dermoscopic image is resized to a square. Training adds color jitter, random
  resized cropping and horizontal flips. Validation uses the full resized image. Both use mean 0.5 and standard deviation 2.

### ISIC 2019 initialization

The B3/ISIC settings initialize the feature extractor from a single EfficientNet-B3 checkpoint trained on eight-class
[ISIC 2019](https://challenge.isic-archive.com/data/#2019) data. Use `--isic-weights /path/to/best.pth` locally, or attach
the [original checkpoint dataset](https://www.kaggle.com/datasets/khnhdngtrnquc/efficientnet-b3-isic2019-best) on Kaggle
if you have access. The DX5 runners verify SHA-256
`b4bc11a37568b50300052e135e476e6def65018793e490d22717709a8c03865c`. Access to that specific checkpoint is required
to repeat the reported ISIC-initialized runs. The four ImageNet settings use openly available pretrained weights.

The [pretraining notebook](notebooks/isic2019_finetune_efficientnet_b3.ipynb) records how the checkpoint was produced.
It held out ISIC images by lesion ID, selected the checkpoint by ISIC validation macro ROC-AUC, and excluded 140 ISIC
images flagged by a similarity screen against the full Derm7pt image collection, including test images. This screen
uses images and does not use Derm7pt diagnosis or concept labels. The DX5 runners train on Derm7pt train and score
only validation. A new pretraining run can produce a different checkpoint hash.

## Configuration

| Backbone | `--backbone` | `--init` | `--image-size` |
|---|---|---|---:|
| EfficientNet-B0 | `efficientnet_b0` | `imagenet` | 299 |
| EfficientNet-B3 | `efficientnet_b3` | `imagenet` | 299 |
| ResNet-50 | `resnet50` | `imagenet` | 299 |
| ViT-B/16 | `vit_b16` | `imagenet` | 299 |
| EfficientNet-B3 | `efficientnet_b3` | `isic` | 299 |
| EfficientNet-B3 | `efficientnet_b3` | `isic` | 512 |

All runs fine-tune their backbone for **100 epochs** with seeds **42, 123, 2026**, batch size 64, and eight accumulation
steps (micro-batch size 8). ViT uses `vit_base_patch16_224.augreg2_in21k_ft_in1k`, positional embedding interpolation,
30 optimizer steps of linear warmup, and global gradient-norm clipping at 1.0.

**Checkpoint selection.** `best_f1` uses the first epoch with the highest validation Macro F1, evaluated with each
model's own inference procedure. `author` is available to reproduce the model-specific rules (highest validation
accuracy for Black-box and CBM, final epoch for ECBM and GA-ECBM). The published aggregates here use `best_f1` for
all four models and the default GA-ECBM objective.

## Code structure

The local code is a small package, [`dx5/`](dx5), with two command-line entry points. The Kaggle notebooks in
[`notebooks/`](notebooks) are the standalone versions that produced the reported runs; they are kept unchanged.

```text
derm7pt_dx5/
  train.py            train + validate one model for one configuration and several seeds
  evaluate.py         re-score an existing checkpoint on validation (diagnosis, concepts, intervention)
  report.py           tables and figure from results/derm7pt_dx5/validation_runs.json
  scripts/train_all.sh  all 6 configurations x 4 models x 3 seeds
  dx5/
    schema.py         classes, concept groups and states, metadata hashes
    config.py         RunConfig: options, result-group name, per-seed directory
    runtime.py        device choice (cuda -> mps -> cpu), seeding, RNG preservation, saving
    data.py           Derm7pt loading and checks, Dataset, transforms, DataLoaders
    backbones.py      EfficientNet-B0/B3, ResNet-50, ViT-B/16, ISIC 2019 weights
    metrics.py        diagnosis, concept and intervention metrics
    models/           StandardModel, JointCBM, ECBM (+ gradient inference), GAECBM
    trainers/         BaseTrainer -> KohTrainer (Black-box, CBM) and EnergyTrainer (ECBM, GA-ECBM)
    summary.py        mean ± s.d. table over seeds
  tests/              unit tests that need no data (python -m unittest discover -s derm7pt_dx5/tests -t derm7pt_dx5)
```

Each trainer keeps its authors' recipe: Black-box and Joint CBM follow `train.py` of Koh et al. (plain shuffling,
epochs counted from 0), while ECBM and GA-ECBM follow xmed-lab/ECBM (inverse class-frequency sampling,
`ReduceLROnPlateau` on the training loss). The package replaced four single-file runners that duplicated the notebook
code and keeps the same computations in the same order, so result groups and file formats are unchanged. In a short
check (EfficientNet-B0, seed 42, 2 epochs of 2 batches on CPU), Black-box, Joint CBM and GA-ECBM reproduced the
old runners' validation reports and checkpoint weights exactly; ECBM was not checked.

## Run experiments

### 1. Training

From the repository root, train one model on one configuration with the three default seeds:

```bash
python derm7pt_dx5/train.py --model ga_ecbm --backbone efficientnet_b3 --init isic --image-size 512
```

All six configurations for the four models:

```bash
bash derm7pt_dx5/scripts/train_all.sh                      # one device, chosen by --device auto
DEVICES=cuda:0,cuda:1 bash derm7pt_dx5/scripts/train_all.sh # seeds split across two GPUs
```

With `--devices cuda:0,cuda:1`, `train.py` starts one process per GPU and splits the seeds between them; each process
logs to `<results-dir>/logs/`. On a GPU with enough memory, `--accumulate 1` processes each batch of 64 at once;
the default `--accumulate 8` (micro-batches of 8) matches the reported runs. With CUDA, data loading uses four workers
and pinned memory by default (`--num-workers` changes it).

Results go to `derm7pt_dx5/runs/derm7pt_dx5/<group>/seed<seed>_e100_acc8/` (`validation.json` and the selected
checkpoint) by default; `--results-dir` picks another base. A run skips seeds that already have a validation report.
`--epochs 2 --max-train-batches 2` gives a quick smoke test.

For Kaggle, use the corresponding standalone notebook and set `BACKBONE`, `INIT`, and `IMAGE_SIZE` in the first code cell.
Make sure `timm` is installed for ViT. The notebooks leave their results under `/kaggle/working/results/derm7pt_dx5/`.

| Model | Trainer | Kaggle notebook |
|---|---|---|
| Black-box | [trainers/blackbox.py](dx5/trainers/blackbox.py) | [Notebook](notebooks/derm7pt_dx5_blackbox.ipynb) |
| Joint CBM | [trainers/cbm.py](dx5/trainers/cbm.py) | [Notebook](notebooks/derm7pt_dx5_cbm.ipynb) |
| ECBM | [trainers/ecbm.py](dx5/trainers/ecbm.py) | [Notebook](notebooks/derm7pt_dx5_ecbm.ipynb) |
| GA-ECBM | [trainers/ga_ecbm.py](dx5/trainers/ga_ecbm.py) | [Notebook](notebooks/derm7pt_dx5_ga_ecbm.ipynb) |
| Additive ECBM, no gate | `--model ga_ecbm --no-gate` | [Notebook](notebooks/derm7pt_dx5_additive_nogate_ebm.ipynb) |

`--no-gate` fixes the image weight to `w(k) = 1` in training and inference (group `ga_ecbm_nogate_*`). GA-ECBM runs
also save `energies_val.pt` next to `validation.json`. The additive-table analysis reads these files. It compares the
model's table with one fitted by an Explainable Boosting Machine on the training concepts, and also scores both tables
without the image branch (an ACC-ECBM-style concept-only baseline):

```bash
pip install interpret-core==0.7.8 scipy
python derm7pt_dx5/posthoc/additive_tables.py \
    --run-group derm7pt_dx5/runs/derm7pt_dx5/ga_ecbm_nogate_efficientnet_b3_isic_512_bestf1_paper --seeds 42,123,2026,7,99
```

### 2. Inference and intervention

Use the same backbone, initialization and resolution as the checkpoint:

```bash
python derm7pt_dx5/evaluate.py --model ga_ecbm \
    --backbone efficientnet_b0 --init imagenet --image-size 299 \
    --checkpoint /path/to/trained/best.pth
```

For concept models, evaluation scores the unintervened prediction and all 127 nonempty subsets of the seven concept
groups. Each intervention supplies the annotated states of the chosen groups. Joint CBM replaces the associated logits
with their reference quantiles. ECBM uses the official gradient-inference procedure adapted to categorical groups,
including the concept-only second round. Evaluation uses the validation split.

For GA-ECBM, `evaluate.py` defaults to a binary evidence gate. A verified state enters the diagnosis update when it
differs from the initial concept prediction. The image weight is `w = 1`, and the intervention budget counts all
verified groups. `--corrections-only` selects this mode explicitly and writes `evaluate_corrections_only.json` by
default. See the [validation comparison](posthoc/results/val_concept_evidence_gate.json).

Use `--gate-off` for the full-update baseline with `w = 1` (`evaluate_gate_off.json`). Use `--legacy-image-gate` to
reproduce the original intervention protocol, which uses all verified states and the checkpoint's `w(k)`
(`evaluate_only.json`). This is the protocol used in the previously reported GA-ECBM results.

### 3. Rebuild tables and figure

```bash
python derm7pt_dx5/report.py --figure figures/derm7pt_dx5_intervention.png
```

The [aggregate JSON](../results/derm7pt_dx5/validation_runs.json) includes all 72 runs, per-class and
per-concept metrics, selected epochs, final-epoch validation scores, and intervention curves by seed. To export the
same format from your own complete raw results, call `report.py --export-from /path/to/results/derm7pt_dx5 --runs /path/to/validation_runs.json`.
The public aggregates omit the raw images, case-level labels and predictions, and model checkpoints.

## Results

The [prediction table](../README.md#derm7pt-five-classes) shows five-class Macro F1 and macro one-vs-rest ROC-AUC.
The same validation split was used for checkpoint selection and reporting. These are descriptive results for three seeds.

### Concept intervention

`k` is the number of verified concept groups. Each point averages all subsets of size `k`. For the early intervention
summary, average the three levels `k = 1, 2, 3` with equal weight. **Help** is the share of all validation cases
that change from incorrect to correct and **harm** is the share that change from correct to incorrect, both relative
to `k = 0`. Concept F1 averages the per-group macro F1 across the seven groups using all defined states. Tables show
mean ± sample s.d. across the three seeds.

![Class accuracy under concept intervention across all six DX5 configurations. Lines show seed means and shaded areas show one sample standard deviation.](../figures/derm7pt_dx5_intervention.png)

| Backbone · initialization · pixels | Model | Concept F1 | Acc. k=1–3 | Help k=1–3 (%) | Harm k=1–3 (%) | Acc. k=7 |
|---|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 · ImageNet · 299 | Joint CBM | 0.291 ± 0.011 | 0.558 ± 0.009 | 2.318 ± 1.073 | 6.241 ± 1.096 | 0.493 ± 0.005 |
| EfficientNet-B0 · ImageNet · 299 | ECBM | 0.393 ± 0.022 | 0.447 ± 0.040 | 7.110 ± 1.360 | 33.363 ± 6.152 | 0.563 ± 0.006 |
| EfficientNet-B0 · ImageNet · 299 | GA-ECBM | 0.384 ± 0.017 | 0.716 ± 0.034 | 4.497 ± 0.786 | 3.312 ± 0.418 | 0.713 ± 0.036 |
| EfficientNet-B3 · ImageNet · 299 | Joint CBM | 0.283 ± 0.006 | 0.527 ± 0.012 | 2.786 ± 0.828 | 6.240 ± 1.138 | 0.493 ± 0.000 |
| EfficientNet-B3 · ImageNet · 299 | ECBM | 0.350 ± 0.044 | 0.386 ± 0.077 | 6.076 ± 0.284 | 39.515 ± 7.172 | 0.530 ± 0.014 |
| EfficientNet-B3 · ImageNet · 299 | GA-ECBM | 0.429 ± 0.020 | 0.745 ± 0.008 | 2.926 ± 0.292 | 1.780 ± 0.694 | 0.762 ± 0.023 |
| ResNet-50 · ImageNet · 299 | Joint CBM | 0.291 ± 0.014 | 0.528 ± 0.029 | 5.930 ± 0.383 | 9.113 ± 3.397 | 0.506 ± 0.055 |
| ResNet-50 · ImageNet · 299 | ECBM | 0.378 ± 0.026 | 0.420 ± 0.016 | 7.545 ± 0.864 | 31.866 ± 1.357 | 0.539 ± 0.028 |
| ResNet-50 · ImageNet · 299 | GA-ECBM | 0.417 ± 0.015 | 0.694 ± 0.034 | 3.813 ± 0.939 | 2.240 ± 0.828 | 0.736 ± 0.035 |
| ViT-B/16 · ImageNet · 299 | Joint CBM | 0.262 ± 0.027 | 0.583 ± 0.030 | 3.290 ± 0.341 | 8.222 ± 1.059 | 0.453 ± 0.073 |
| ViT-B/16 · ImageNet · 299 | ECBM | 0.339 ± 0.043 | 0.345 ± 0.165 | 6.193 ± 0.955 | 42.926 ± 17.705 | 0.409 ± 0.076 |
| ViT-B/16 · ImageNet · 299 | GA-ECBM | 0.335 ± 0.017 | 0.708 ± 0.012 | 1.149 ± 0.340 | 0.756 ± 0.814 | 0.719 ± 0.021 |
| EfficientNet-B3 · ISIC 2019 · 299 | Joint CBM | 0.304 ± 0.037 | 0.634 ± 0.012 | 3.562 ± 0.521 | 13.749 ± 0.346 | 0.509 ± 0.021 |
| EfficientNet-B3 · ISIC 2019 · 299 | ECBM | 0.283 ± 0.053 | 0.296 ± 0.126 | 5.172 ± 1.673 | 49.347 ± 10.728 | 0.545 ± 0.010 |
| EfficientNet-B3 · ISIC 2019 · 299 | GA-ECBM | 0.434 ± 0.010 | 0.769 ± 0.018 | 2.258 ± 1.216 | 1.665 ± 0.252 | 0.747 ± 0.045 |
| EfficientNet-B3 · ISIC 2019 · 512 | Joint CBM | 0.335 ± 0.044 | 0.605 ± 0.008 | 4.841 ± 1.407 | 11.469 ± 0.409 | 0.509 ± 0.019 |
| EfficientNet-B3 · ISIC 2019 · 512 | ECBM | 0.416 ± 0.041 | 0.486 ± 0.054 | 5.164 ± 1.513 | 32.774 ± 4.583 | 0.522 ± 0.034 |
| EfficientNet-B3 · ISIC 2019 · 512 | GA-ECBM | 0.432 ± 0.005 | 0.776 ± 0.007 | 2.408 ± 0.560 | 2.182 ± 0.505 | 0.757 ± 0.008 |

GA-ECBM had the lowest mean early-intervention harm in all six settings. This compares each model's own intervention
procedure at the checkpoint chosen for diagnosis. A checkpoint selected for diagnosis can have poorer concept recovery
than a later checkpoint, and the curves measure the effect of both checkpoint selection and the intervention procedure.

## References

- J. Kawahara et al. *Seven-Point Checklist and Skin Lesion Classification Using Multitask Multimodal Neural Nets*.
  IEEE JBHI, 2019. [Dataset and code](https://github.com/jeremykawahara/derm7pt)
- P. W. Koh et al. *Concept Bottleneck Models*. ICML, 2020. [Paper](https://proceedings.mlr.press/v119/koh20a.html)
- X. Xu et al. *Energy-Based Concept Bottleneck Models: Unifying Prediction, Concept Intervention, and Probabilistic
  Interpretations*. ICLR, 2024. [Official implementation](https://github.com/xmed-lab/ECBM)
