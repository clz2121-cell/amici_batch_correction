# Batch-Aware AMICI: Batch Correction for Spatial Cell–Cell Interaction Inference

BMCS 4480 Final Project — Columbia University, Fall 2026
Team: Siddhartha Reddy, Carly Zhao, Aditya Arun

## Overview

[AMICI](https://github.com/azizilab/amici) predicts each cell's expression as a cell-type baseline plus an attention-based residual from its spatial neighbors, and reads cell–cell interactions from that residual. When several tissue sections are trained together, they share one baseline per cell type, so technical shifts between sections (batch effects) end up in the residual and can be mistaken for interactions.

We test three changes to AMICI:

| Change | What it does |
|---|---|
| **Per-batch baseline** | each (batch, cell type) gets its own mean, which absorbs additive shifts between batches |
| **Residual centering** | the residual must average to zero within each (batch, cell type) group |
| **Neighbor input centering** | each neighbor's expression is centered on its own (batch, cell type) mean before attention |

**AMICIBaseline** has only the per-batch baseline; **AMICIBatch** has all three. We evaluate them on three datasets:

1. [3ct synthetic](#1-3ct-synthetic-benchmark): two slices with planted interactions and a controlled batch effect
2. [Xenium breast cancer](#2-xenium-breast-cancer): semi-synthetic, with simulated batch effects on real tissue coordinates
3. [MERFISH](#3-merfish): two real mouse hypothalamus sections, no added batch effect

## Repository structure

```
amici_batch_correction/
├── environment.yml, requirements-lock.txt   # environment for the 3ct experiment
├── data/3ct/                # generate the 3ct two-slice data and induce the batch effect
├── models/baseline/         # AMICIBaseline
├── amici_benchmark/         # the AMICI authors' benchmark scripts, unmodified
├── experiments/3ct/         # runners: original AMICI and AMICIBaseline on 3ct
├── notebooks/               # 3ct_tutorial.ipynb: the 3ct experiment with our trained models
├── results/3ct/             # 3ct summary over 5 seeds (tables, stats, figure)
└── validation/sidd/         # Xenium and MERFISH experiments, AMICIBatch ablations (own environment)
```

## Installation (3ct experiment)

```bash
git clone https://github.com/clz2121-cell/amici_batch_correction.git
cd amici_batch_correction
conda env create -f environment.yml && conda activate amici-batch
python -m ipykernel install --user --name amici-batch --display-name "Python (amici-batch)"
```

Without conda, use `uv venv --python 3.11 .venv311` and `uv pip install -r requirements-lock.txt --index-strategy unsafe-best-match`. Tested with Python 3.11, PyTorch 2.15.0 (CPU), amici-st `12e016d` and scvi-tools 1.2.2. The Xenium and MERFISH experiments use a separate environment; see [`validation/sidd/`](validation/sidd/README.md).

---

## 1. 3ct synthetic benchmark

**Data.** AMICI's PBMC benchmark (10x Fresh 68k PBMCs, 500 highly variable genes, three Leiden clusters), laid out as two slices of 20,000 cells each, with two planted interactions (cluster `0` → `2`, length scale 10; cluster `3` → `0`, length scale 20). Each dataset seed has a **clean** version and an **induced** version, in which every slice-B cell of a type is shifted along PC1 by the same amount. Seeds 40–44. Details: [`data/3ct/README.md`](data/3ct/README.md).

**Experiment.** Original AMICI and AMICIBaseline, each trained on clean and induced data, with identical hyperparameters and splits; all runs are scored by AUPRC against the clean ground truth.

**Run it**

- *With our trained models (a few minutes):* open [`notebooks/3ct_tutorial.ipynb`](notebooks/3ct_tutorial.ipynb) with the **Python (amici-batch)** kernel and run all cells. It downloads the seed-44 data and trained models from the repo's GitHub releases (`tutorial-data`, `tutorial-data-models`).
- *From scratch (seed 40 shown):*

```bash
python data/3ct/generate_two_slice.py --seed 40
python data/3ct/induce_batch.py data/3ct/generated/3ct_twoslice_40.h5ad
D=data/3ct/generated; GT=results/3ct/3ct_twoslice_40
python experiments/3ct/run_amici_pipeline.py $D/3ct_twoslice_40.h5ad --name 3ct_twoslice --seed 40
python experiments/3ct/run_amici_pipeline.py $D/3ct_twoslice_40_induced.h5ad --name 3ct_twoslice_induced --seed 40 --gt-from $GT
python experiments/3ct/run_amici_baseline.py $D/3ct_twoslice_40.h5ad --name 3ct_twoslice_baseline --seed 40 --model baseline --gt-from $GT
python experiments/3ct/run_amici_baseline.py $D/3ct_twoslice_40_induced.h5ad --name 3ct_twoslice_induced_baseline --seed 40 --model baseline --gt-from $GT
```

Each run writes `results/3ct/<name>_<seed>/summary.csv`. The first run must finish first (it makes the ground truth); finished steps are skipped on rerun.

**Results** (mean AUPRC over 5 seeds; paired t-test, AMICIBaseline vs. AMICI)

| Data | Model | Gene | Sender | Receiver |
|---|---|---:|---:|---:|
| Clean | AMICI | 0.94 | 0.40 | 0.90 |
| Clean | AMICIBaseline | 0.94 | 0.43 | 0.87 |
| Induced | AMICI | 0.39 | 0.20 | 0.54 |
| Induced | AMICIBaseline | **0.76** (p = 0.002) | 0.43 (p = 0.051) | **0.82** (p = 0.041) |

The batch effect sharply lowers AMICI's performance; the per-batch baseline recovers most of it and changes nothing on clean data (all p ≥ 0.46). Tables, tests and figure: [`results/3ct/`](results/3ct/).

---

## 2. Xenium breast cancer

**Data.** AMICI's semi-synthetic breast cancer benchmark: 38,845 cells, 500 genes, seven cell types, real Xenium coordinates with simulated expression and three planted interactions. We split the tissue into two batches and perturb batch B with an additive PC1 shift or a multiplicative log-normal perturbation (σ = 1), and compare random vs. spatially coherent batch assignments.

**Experiment.** Original AMICI vs. AMICIBaseline, plus AMICIBatch ablations; three training seeds (21, 42, 99), fixed split. Code, commands and input locations: [`validation/sidd/`](validation/sidd/README.md) and [`EXPERIMENTS.md`](validation/sidd/EXPERIMENTS.md).

**Results** (mean AP over three seeds, original AMICI → AMICIBaseline)

| Condition | Gene | Sender | Receiver |
|---|---:|---:|---:|
| Clean | 0.938 → 0.921 | 0.207 → 0.194 | 0.549 → 0.521 |
| PC1 shift | 0.912 → 0.929 | 0.259 → 0.329 | 0.548 → 0.625 |
| Log-normal σ = 1 | 0.903 → 0.909 | 0.211 → 0.212 | 0.595 → 0.657 |

With a randomly scattered batch, the baseline recovered most of the loss from the PC1 shift (sender AP 0.133 → 0.238). With a spatially coherent batch, it did worse than AMICI (0.289 → 0.199), so its benefit depends on how the batch is arranged in the tissue. [Full results](validation/sidd/results/published/breast_final_validation/).

---

## 3. MERFISH

**Data.** Two adjacent mouse hypothalamus sections (Slices 8 and 9, Mouse1) from the [SpaBEAT MERFISH dataset](https://zenodo.org/records/21319752): 11,483 cells, 155 genes, 15 cell types. Section is the batch; nothing is added. Batch separation is weak (within-cell-type batch ASW 0.0032).

**Experiment.** Original AMICI vs. full AMICIBatch, three training seeds (22, 38, 42), neighbors restricted to the same section. With no ground truth, we measure held-out reconstruction MSE and how consistent the inferred interactions are across the two sections. Code: [`validation/sidd/experiments/merfish_real/`](validation/sidd/experiments/merfish_real/).

**Results** (mean over three seeds)

| Metric | AMICI | AMICIBatch |
|---|---:|---:|
| Test MSE (lower is better) | 0.2646 | 0.2629 |
| Cross-section Spearman ρ | 0.480 | 0.778 |
| Top-10 interaction overlap | 50.0% | 63.3% |

Without residual centering, the gain mostly disappears (ρ = 0.557), so residual centering drives it. Higher consistency is not proof of more accurate interactions. [Full results](validation/sidd/results/published/merfish_real/).

---

## Limitations

- The per-batch baseline removes only a mean offset per (batch, cell type). It can't fully remove multiplicative or nonlinear effects, and it can also remove real biological differences when batch and tissue region overlap.
- The current neighbor input centering gives every sender its receiver's batch. This is wrong for mixed-batch neighborhoods (about 50% of edges in the Xenium PC1 setup), so full-AMICIBatch Xenium results are exploratory. MERFISH is unaffected (same-section neighbors only).
- 3ct and Xenium batch effects are simulated; MERFISH has no ground truth and uses two sections from one mouse.

## Contributors

| Name | Contributions |
|---|---|
| Siddhartha Reddy | [e.g., Xenium and MERFISH experiments, AMICIBatch ablations] |
| Carly Zhao | [e.g., AMICIBaseline, 3ct synthetic benchmark, tutorial] |
| Aditya Arun | [ ] |

## References

- Hong, J., Desai, K., et al. AMICI: Attention Mechanism Interpretation of Cell–cell Interactions. *bioRxiv* (2025). doi:10.1101/2025.09.22.677860
- 10x Genomics. Fresh 68k PBMCs (Donor A).
- Xenium breast cancer benchmark: [dataset provenance](validation/sidd/configs/dataset_provenance.json)
- SpaBEAT MERFISH dataset (Mouse1, Slices 8 and 9). [Zenodo 21319752](https://zenodo.org/records/21319752)

This project builds on the [AMICI codebase](https://github.com/azizilab/amici) (CC BY-NC 4.0); `amici_benchmark/` holds the authors' benchmark scripts, unmodified.