# Batch-Aware AMICI: Batch Correction for Spatial Cell–Cell Interaction Inference

BMCS 4480 Final Project — Columbia University, Fall 2026
Team: Siddhartha Reddy, Carly Zhao, Aditya Arun

## Overview

[AMICI](https://github.com/azizilab/amici) predicts each cell's expression as a cell-type baseline plus an attention-based residual from its spatial neighbors, and reads cell–cell interactions from that residual. When several tissue sections are trained together, technical shifts between them (batch effects) end up in the residual and can be mistaken for interactions. This repo tests three changes to AMICI:

| Change | What it does |
|---|---|
| **Per-batch baseline** | each (batch, cell type) gets its own mean, which absorbs additive shifts between batches |
| **Residual centering** | the residual must average to zero within each (batch, cell type) group |
| **Neighbor input centering** | each neighbor's expression is centered on its own (batch, cell type) mean before attention |

**AMICIBaseline** has only the per-batch baseline; **AMICIBatch** has all three. They are evaluated on three datasets: a 3ct synthetic two-slice benchmark, a semi-synthetic Xenium breast cancer benchmark, and two real MERFISH sections.

## Repository structure

```
amici_batch_correction/
├── environment.yml          # conda environment for the 3ct experiment
├── requirements-lock.txt    # exact package versions (pip / uv)
├── data/3ct/                # generate the 3ct two-slice data and induce the batch effect
├── models/baseline/         # AMICIBaseline
├── amici_benchmark/         # the AMICI authors' benchmark scripts (training + scoring), unmodified
├── experiments/3ct/         # runners: original AMICI and AMICIBaseline on 3ct
├── notebooks/               # 3ct_tutorial.ipynb: the 3ct experiment with our trained models
├── results/3ct/             # 3ct outputs and summary over dataset seeds
└── validation/sidd/         # Xenium and MERFISH experiments and AMICIBatch ablations (own environment)
    ├── experiments/         # MERFISH pipeline, 3ct ablations, batch diagnostics
    ├── scripts/             # Xenium runners, batch-effect simulations, summaries
    ├── src/                 # shared simulation and evaluation code
    ├── configs/             # dataset provenance and simulation settings
    ├── reproducibility/     # package versions, source commits, input checksums
    └── results/published/   # result snapshots
```

---

## 1. 3ct synthetic benchmark

### Setup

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
python scripts/repro_ablation.py --dataset lognormal_sigma1 \
    --input data/processed/sigma_cuda_sweep/lognormal_sigma_1_seed4101.h5ad \
    --variant idea1 --seed 42 --epochs 400 --score-interactions
```

Other simulations and diagnostics:

| Purpose | Script |
|---|---|
| Log-normal magnitude sweep | `scripts/sigma_amici_sweep.py` |
| Global vs. cell-type-specific effects | `scripts/celltype_vs_gene_induction.py` |
| PC1 perturbations | `scripts/pc1_batch_induction.py`, `scripts/pc1_nonlinear_batch_v2.py` |
| scVI latent-space perturbation | `scripts/scvi_latent_batch_induction.py` |
| Batch-strength diagnostics | `experiments/batch_validation/diagnose.py` |

Variants, switches and protocols: [`EXPERIMENTS.md`](validation/sidd/EXPERIMENTS.md).

### MERFISH

Two adjacent mouse hypothalamus sections (Slices 8 and 9, Mouse1) from the [SpaBEAT MERFISH dataset](https://zenodo.org/records/21319752).

```bash
# 1. Download and prepare the two sections
python experiments/merfish_real/download.py --out results/merfish_real/raw
python -m zipfile -e results/merfish_real/raw/MERFISH_converted.zip results/merfish_real/raw
python experiments/merfish_real/prepare.py \
    results/merfish_real/raw/MERFISH_converted/Slice_8/Slice_8_float32.h5ad \
    results/merfish_real/raw/MERFISH_converted/Slice_9/Slice_9_float32.h5ad \
    --slice-key slice_id --type-key ground_truth --coord-key spatial \
    --expression normalized --seed 22 --out results/merfish_real/data

# 2. Train original AMICI and AMICIBatch, then evaluate
for seed in 22 38 42; do
  python experiments/merfish_real/run_pair.py --data results/merfish_real/data/pilot.h5ad \
      --out "results/merfish_real/seed${seed}" --seed "$seed" --max-epochs 50 --device gpu
  python experiments/merfish_real/evaluate.py --data results/merfish_real/data/pilot.h5ad \
      --run "results/merfish_real/seed${seed}" --min-receivers 10 --top-k 10
done
```

Use `--device cpu` without a GPU. For ablations, run `experiments/merfish_real/run_ablation.py` with `--variant no_residual_center`, `baseline_only`, `no_baseline` or `no_input_center` (plus `--baseline-run results/merfish_real/seed<seed>`), then `evaluate.py` on its output.

### 3ct ablations

Additional 3ct experiments (all combinations of the three changes, batch-strength sweep, preprocessing comparisons) are in [`experiments/carly_twoslice/`](validation/sidd/experiments/carly_twoslice/README.md):

```bash
for stage in reproduction ablation frozen preprocessing severity; do
  bash experiments/carly_twoslice/run_stage.sh "$stage" 22 38 42
done
python experiments/carly_twoslice/summary.py
```

---

## Contributors

| Name | Contributions |
|---|---|
| Siddhartha Reddy | [ ] |
| Carly Zhao | [ ] |
| Aditya Arun | [ ] |

## References

- Hong, J., Desai, K., et al. AMICI: Attention Mechanism Interpretation of Cell–cell Interactions. *bioRxiv* (2025). doi:10.1101/2025.09.22.677860
- 10x Genomics. Fresh 68k PBMCs (Donor A).
- Xenium breast cancer benchmark: [dataset provenance](validation/sidd/configs/dataset_provenance.json)
- SpaBEAT MERFISH dataset (Mouse1, Slices 8 and 9). [Zenodo 21319752](https://zenodo.org/records/21319752)

This project builds on the [AMICI codebase](https://github.com/azizilab/amici) (CC BY-NC 4.0); `amici_benchmark/` holds the authors' benchmark scripts, unmodified.