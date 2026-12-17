# Batch-Aware AMICI: Batch Correction for Spatial Cell–Cell Interaction Inference

BMCS 4480 Final Project — Columbia University, Fall 2026
Team: [Name 1], [Name 2], [Name 3]

## Overview

[AMICI](https://github.com/azizilab/amici) (Attention-Mechanism Interpretation of Cell–cell Interactions) is an interpretable, attention-based model that infers cell–cell interactions from single-cell-resolution spatial transcriptomics data. A receiver cell attends to its neighboring sender cells, and the attention-weighted combination of their influences explains how the receiver's expression departs from its cell-type baseline.

When AMICI is trained on several tissue slices at once, all slices share the same cell-type baselines. Technical differences between slices (batch effects) then have nowhere to go except the neighborhood residual, so the model can mistake them for cell–cell interactions.

This project extends AMICI with a **per-batch baseline mean** (AMICIBaseline). Each slice gets its own cell-type baseline, which absorbs technical shifts between slices and leaves the attention-based residual to capture neighborhood-driven biology. We test it on three datasets:

1. [**3ct synthetic**](#1-3ct-synthetic-benchmark): a semi-synthetic two-slice benchmark with planted interactions and a controlled batch effect
2. [**Xenium breast cancer**](#2-xenium-breast-cancer): real multi-sample data
3. [**MERFISH**](#3-merfish): real multi-sample data

## Repository structure

```
amici_batch_correction/
├── README.md
├── environment.yml          # conda environment
├── requirements-lock.txt    # exact package versions (pip / uv)
├── data/                    # one subfolder per dataset: scripts to build or prepare it
│   └── 3ct/                 # 3ct synthetic two-slice data (see data/3ct/README.md)
├── models/
│   └── baseline/            # AMICIBaseline (see models/README.md)
├── amici_benchmark/         # the AMICI authors' benchmark scripts (training + evaluation), unmodified
├── experiments/
│   └── 3ct/                 # runners: original AMICI and AMICIBaseline on the 3ct data
├── notebooks/
│   └── 3ct_tutorial.ipynb   # the 3ct experiment end to end, using our trained models
├── results/                 # run outputs (see results/README.md)
└── validation/              # additional validation experiments
```

## Installation

Clone the repo and set up the environment once, from the repo folder.

**With conda:**
```bash
git clone https://github.com/clz2121-cell/amici_batch_correction.git
cd amici_batch_correction
conda env create -f environment.yml
conda activate amici-batch
python -m ipykernel install --user --name amici-batch --display-name "Python (amici-batch)"
```

**Without conda** (e.g. a GitHub Codespace):
```bash
git clone https://github.com/clz2121-cell/amici_batch_correction.git
cd amici_batch_correction
pip install uv
uv venv --python 3.11 .venv311
source .venv311/bin/activate
uv pip install -r requirements-lock.txt --index-strategy unsafe-best-match
python -m ipykernel install --user --name amici-batch --display-name "Python (amici-batch)"
```

Tested with Python 3.11, PyTorch 2.15.0 (CPU build), amici-st (commit `12e016d`) and scvi-tools 1.2.2. `requirements-lock.txt` is the exact package set we ran on. A GPU speeds up training but isn't required.

---

## 1. 3ct synthetic benchmark

### The data

A semi-synthetic two-slice dataset built on AMICI's PBMC benchmark. Cells come from the 10x Genomics **Fresh 68k PBMC** dataset, clustered with scVI; three cell types (Leiden clusters `3`, `0` and `2`) are laid out in two tissue slices, A and B, of 20,000 cells each. Two cell–cell interactions are planted:

| Interaction | Sender | Receiver | Length scale |
|---|---|---|---|
| interaction_1 | cluster `0` | cluster `2` | 10 |
| interaction_2 | cluster `3` | cluster `0` | 20 |

A receiver becomes its interacting subtype (`_sub1`) if a sender is within the length scale, and its neutral subtype (`_sub0`) otherwise, so the ground truth is known exactly.

Each dataset seed has two versions with the same cells, positions, labels and train/test split:
- **clean**: no batch effect
- **induced**: every slice-B cell of a cell type shifted along PC1 by the same amount (a per-cell-type technical batch effect)

We used dataset seeds **40, 41, 42, 43, 44**. Details: [`data/3ct/README.md`](data/3ct/README.md).

### The experiment

Two models, each on both versions of the data, evaluated on the AMICI benchmark's three tasks (gene, neighbor interaction, receiver subtype) by AUPRC:

| Run | Model | Data | What it shows |
|---|---|---|---|
| 1 | original AMICI | clean | the reference: how well AMICI recovers the planted interactions with no batch effect |
| 2 | original AMICI | induced | how much the batch effect hurts AMICI |
| 3 | AMICIBaseline | clean | that the per-batch baseline doesn't hurt when there's no batch effect |
| 4 | AMICIBaseline | induced | how much the per-batch baseline recovers |

All four runs use the same AMICI benchmark scripts (`amici_benchmark/`), hyperparameters and train/test split; the only difference between runs 1 and 3, or 2 and 4, is the model. Runs 2–4 are scored against run 1's ground truth, so the batch effect isn't built into the "truth".

### Option A: reproduce our results with the tutorial (a few minutes)

Open [`notebooks/3ct_tutorial.ipynb`](notebooks/3ct_tutorial.ipynb), choose the kernel **Python (amici-batch)**, set `SEED` and run all cells. It downloads the seed's datasets and our trained models from the repo's GitHub releases, shows a UMAP of the batch effect, runs the four runs (reusing the trained models, so nothing is retrained) and plots the results.

| Release | Contents |
|---|---|
| `tutorial-data` | `3ct_twoslice_<seed>.h5ad`, `3ct_twoslice_<seed>_induced.h5ad` and their `_meta.json` files |
| `tutorial-data-models` | `3ct_seed<seed>_trained_runs.zip`: the four trained runs for the seed, unzipped into `results/3ct/` |

### Option B: run everything from scratch

Run from the repo root. Shown for seed 40; repeat with another `--seed` for each dataset.

**1. Generate the clean data and induce the batch effect**

```bash
python data/3ct/generate_two_slice.py --seed 40
python data/3ct/induce_batch.py data/3ct/generated/3ct_twoslice_40.h5ad
```

This writes `data/3ct/generated/3ct_twoslice_40.h5ad` (clean) and `data/3ct/generated/3ct_twoslice_40_induced.h5ad` (induced). The PBMC data is downloaded automatically, and clustering trains an scVI model, so this takes a while. Options (cells per slice, gap between slices, shift size and mode) are in [`data/3ct/README.md`](data/3ct/README.md).

**2. Train and evaluate the four runs**

```bash
# Run 1: original AMICI, clean (also makes the ground truth the other runs are scored against)
python experiments/3ct/run_amici_pipeline.py data/3ct/generated/3ct_twoslice_40.h5ad \
    --name 3ct_twoslice --seed 40

# Run 2: original AMICI, induced
python experiments/3ct/run_amici_pipeline.py data/3ct/generated/3ct_twoslice_40_induced.h5ad \
    --name 3ct_twoslice_induced --seed 40 --gt-from results/3ct/3ct_twoslice_40

# Run 3: AMICIBaseline, clean
python experiments/3ct/run_amici_baseline.py data/3ct/generated/3ct_twoslice_40.h5ad \
    --name 3ct_twoslice_baseline --seed 40 --model baseline \
    --gt-from results/3ct/3ct_twoslice_40

# Run 4: AMICIBaseline, induced
python experiments/3ct/run_amici_baseline.py data/3ct/generated/3ct_twoslice_40_induced.h5ad \
    --name 3ct_twoslice_induced_baseline --seed 40 --model baseline \
    --gt-from results/3ct/3ct_twoslice_40
```

Each run writes to `results/3ct/<name>_<seed>/`, with a `summary.csv` holding the three AUPRCs. Run 1 has to finish before runs 2–4. Steps whose outputs already exist are skipped, so a crashed run can simply be rerun. Always pass `--seed`: it's only used in folder names, and it defaults to 40. Original AMICI sweeps 8 hyperparameter settings and keeps the best; AMICIBaseline trains once at the best original-AMICI setting, so both models are compared at the same settings.

### Results

[2–4 sentences, filled in once the results are final, e.g. mean AUPRC ± SD over the 5 seeds for each run and task.]

---

## 2. Xenium breast cancer

*To be filled in.*

### The data

### The experiment

### How to run it

### Results

---

## 3. MERFISH

*To be filled in.*

### The data

### The experiment

### How to run it

### Results

---

## Limitations

- AMICIBaseline only corrects the mean: an additive per-slice, per-cell-type offset. A multiplicative batch effect wouldn't be fully removed.
- The residual isn't centered, so attention can still learn to add part of a group-wide shift back into the residual.
- [Add others, e.g. from the Xenium and MERFISH experiments.]

## Contributors

| Name | Contributions |
|---|---|
| [Name 1] | [e.g., model implementation, 3ct synthetic benchmark] |
| [Name 2] | [e.g., Xenium analysis] |
| [Name 3] | [e.g., MERFISH analysis] |

## References

- Hong, J., Desai, K., et al. AMICI: Attention Mechanism Interpretation of Cell–cell Interactions. *bioRxiv* (2025). doi:10.1101/2025.09.22.677860
- 10x Genomics. Fresh 68k PBMCs (Donor A). [citation]
- [Xenium dataset citation]
- [MERFISH dataset citation]

## Acknowledgments

This project builds on the [AMICI codebase](https://github.com/azizilab/amici) (CC BY-NC 4.0); `amici_benchmark/` holds the authors' benchmark scripts, unmodified. [Thank course staff / TAs as appropriate.]