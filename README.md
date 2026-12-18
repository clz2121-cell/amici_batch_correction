# Batch-Aware AMICI: Batch Correction for Spatial Cell–Cell Interaction Inference

BMCS 4480 Final Project — Columbia University, Fall 2026
Team: Siddhartha Reddy, Carly Zhao, Aditya Arun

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
├── environment.yml          # conda environment for the 3ct experiment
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
conda env create -f environment.yml && conda activate amici-batch
python -m ipykernel install --user --name amici-batch --display-name "Python (amici-batch)"
```

Without conda: `uv venv --python 3.11 .venv311`, activate it, then `uv pip install -r requirements-lock.txt --index-strategy unsafe-best-match`. Tested with Python 3.11, PyTorch 2.15.0 (CPU), amici-st `12e016d` and scvi-tools 1.2.2. A GPU is not required.

### Option A: tutorial with our trained models (a few minutes)

Open [`notebooks/3ct_tutorial.ipynb`](notebooks/3ct_tutorial.ipynb), choose the **Python (amici-batch)** kernel and run all cells. It downloads the seed-44 datasets and trained models from the repo's GitHub releases (`tutorial-data`, `tutorial-data-models`), shows the batch effect, and runs and scores the four runs without retraining.

### Option B: from scratch

Run from the repo root. Shown for dataset seed 40; repeat with another `--seed` for each dataset (we used 40–44).

```bash
# 1. Generate the clean two-slice data and the induced version (PC1 shift on slice B)
python data/3ct/generate_two_slice.py --seed 40
python data/3ct/induce_batch.py data/3ct/generated/3ct_twoslice_40.h5ad

# 2. Train and score the four runs
D=data/3ct/generated; GT=results/3ct/3ct_twoslice_40
python experiments/3ct/run_amici_pipeline.py $D/3ct_twoslice_40.h5ad --name 3ct_twoslice --seed 40
python experiments/3ct/run_amici_pipeline.py $D/3ct_twoslice_40_induced.h5ad --name 3ct_twoslice_induced --seed 40 --gt-from $GT
python experiments/3ct/run_amici_baseline.py $D/3ct_twoslice_40.h5ad --name 3ct_twoslice_baseline --seed 40 --model baseline --gt-from $GT
python experiments/3ct/run_amici_baseline.py $D/3ct_twoslice_40_induced.h5ad --name 3ct_twoslice_induced_baseline --seed 40 --model baseline --gt-from $GT
```

- The first run makes the ground truth that the other three are scored against, so it must finish first.
- Each run writes to `results/3ct/<name>_<seed>/`; `summary.csv` holds the gene, sender and receiver AUPRCs.
- Finished steps are skipped on rerun, so a crashed run can simply be restarted.
- Always pass `--seed`: it's only used in folder names and defaults to 40.

Data-generation options (cells per slice, gap between slices, shift size and mode) are in [`data/3ct/README.md`](data/3ct/README.md).

---

## 2. Xenium breast cancer and MERFISH

These experiments live in [`validation/sidd/`](validation/sidd/README.md), with their own environment and pinned AMICI source. Run all commands from `validation/sidd/`.

### Setup

Use a Python 3.11 environment matching [`reproducibility/environment_versions.txt`](validation/sidd/reproducibility/environment_versions.txt) (we used a conda env named `amici-gpu`, PyTorch 2.6.0 + CUDA 12.4, scvi-tools 1.2.2). Then fetch the pinned sources:

```bash
cd validation/sidd
git clone https://github.com/azizilab/amici.git external/amici
git -C external/amici checkout --detach ea78c1854f8d7496b8da1a0e731accf6e0a3c21a
export PYTHONPATH="$PWD/external/amici/src${PYTHONPATH:+:$PYTHONPATH}"
bash experiments/carly_twoslice/setup_sources.sh
mkdir -p external/carly_batch_correction
cp experiments/carly_twoslice/vendor/amici_batch.py external/carly_batch_correction/
```

### Xenium breast cancer

The input data are not in git. Restore them to these paths (relative to `validation/sidd/`) and check them against [`reproducibility/input_hashes.sha256`](validation/sidd/reproducibility/input_hashes.sha256):

| Input | Path |
|---|---|
| Clean benchmark | `data/raw/breast_cancer_42.h5ad` |
| PC1-shift input | `results/carly_pc1_amici_trial/shift_2_seed_0/carly_pc1_full.h5ad` |
| Log-normal σ = 1 input | `data/processed/sigma_cuda_sweep/lognormal_sigma_1_seed4101.h5ad` |
| Fixed splits | `results/clean_baseline/manifests/splits.csv` |
| Interaction rules | `results/clean_baseline/manifests/interactions.json` |

Original AMICI vs. AMICIBaseline:

```bash
for seed in 21 42 99; do
  for dataset in clean pc1 lognormal_sigma1; do
    for variant in original baseline; do
      python scripts/breast_carly_baseline.py --dataset "$dataset" --variant "$variant" \
          --seed "$seed" --score-interactions
    done
  done
done
```

Random vs. spatially coherent batch assignment:

```bash
python scripts/breast_final_prepare.py
bash scripts/run_breast_final.sh coherence 21 42 99
```

Architecture ablations (e.g., per-batch baseline + residual centering, without input centering):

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
| Siddhartha Reddy | [ ] |
| Carly Zhao | [ ] |
| Aditya Arun | [ ] |

## References

- Hong, J., Desai, K., et al. AMICI: Attention Mechanism Interpretation of Cell–cell Interactions. *bioRxiv* (2025). doi:10.1101/2025.09.22.677860
- 10x Genomics. Fresh 68k PBMCs (Donor A). [citation]
- [Xenium dataset citation]
- [MERFISH dataset citation]

## Acknowledgments

This project builds on the [AMICI codebase](https://github.com/azizilab/amici) (CC BY-NC 4.0); `amici_benchmark/` holds the authors' benchmark scripts, unmodified.