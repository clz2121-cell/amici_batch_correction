# Batch-Aware AMICI: Batch Correction for Spatial Cell–Cell Interaction Inference

BMCS 4480 Final Project — Columbia University, Fall 2026
Team: [Name 1], [Name 2], [Name 3]

## Overview

[AMICI](https://github.com/azizilab/amici) (Attention-Mechanism Interpretation of Cell–cell Interactions) is an interpretable, attention-based model that infers cell–cell interactions from single-cell-resolution spatial transcriptomics data. A receiver cell attends to its neighboring sender cells, and the attention-weighted combination of their influences explains how the receiver's expression departs from its cell-type baseline.

When AMICI is trained on several tissue slices at once, all slices share the same cell-type baselines. Technical differences between slices (batch effects) can contaminate the neighborhood residual, which may lead the model to mistake technical variation for cell–cell interactions.

This project extends AMICI with a **per-batch, per-cell-type baseline mean** (AMICIBaseline) to account for systematic expression differences. We also evaluate AMICIBatch extensions that center the neighborhood residual within batch and cell-type groups and center sender expression before attention. These changes aim to separate technical shifts from neighborhood-driven variation. We test the approaches on three datasets:

1. [**3ct synthetic**](#1-3ct-synthetic-benchmark): a semi-synthetic two-slice benchmark with planted interactions and a controlled batch effect
2. [**Xenium breast cancer**](#2-xenium-breast-cancer): a semi-synthetic benchmark with real spatial geometry, simulated expression and induced technical batches
3. [**MERFISH**](#3-merfish): two real adjacent mouse-brain sections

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
    └── sidd/                # Xenium and MERFISH code, result snapshots and reproducibility files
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

---

## 2. Xenium breast cancer

### The data

A **semi-synthetic single-cell breast cancer benchmark** built from Xenium spatial coordinates and cell-type annotations, with simulated expression and known interaction labels. The benchmark used here contains 38,845 cells, 500 genes and seven cell types. It is not a collection of independent patient samples: we simulate two technical batches on the same spatial tissue, leaving batch A unchanged and perturbing batch B. The original cells, coordinates and interaction labels are retained.

| Interaction | Sender | Receiver | Length scale |
|---|---|---|---|
| interaction_1 | Macrophages | DCIS | 40 |
| interaction_2 | T cells | Endothelial | 25 |
| interaction_3 | Invasive tumor | Myoepi | 15 |

The main conditions are clean (no induced shift), a within-cell-type PC1-directed additive shift, and log-normal multiplicative count perturbations (σ = 1 for the primary model comparison). Additional experiments sweep perturbation magnitude (σ = 0.5–2.0), compare global gene-level and cell-type-specific effects, examine PC1 nonlinear and scVI latent-space perturbations, and compare random versus spatially coherent batch assignments.

The [dataset provenance](validation/sidd/configs/dataset_provenance.json) records the input hash and verified spatial source; this regenerated benchmark is not byte-identical to the published AMICI benchmark.

### The experiment

We compare the original upstream AMICI with the dedicated AMICIBaseline implementation, and separately run architectural ablations of AMICIBatch (correction disabled, batch baseline, residual centering, sender-only normalization, and combinations). The dedicated baseline uses the non-test pool for its expression profiles; the separate ablation runner fits batch profiles and calibrates residual centering using optimization-training cells only.

The main runs use a fixed split (31,851 training, 3,539 validation and 3,455 test cells), training seeds 21, 42 and 99, 10 attention heads, 50 spatial neighbors, batch size 256, learning rate 0.001, and up to 400 epochs with early stopping (patience 20). Gene AP is evaluated against the full-tissue clean differential-expression reference; sender and receiver AP use held-out receivers with transductive spatial neighbor context. A distance-only sender score serves as a geometry control. Batch strength is characterized independently of AMICI using within-cell-type batch silhouette, neighborhood inverse Simpson index, standardized expression shifts, and batch-prediction AUROC in selected experiments.

### How to run it

The Xenium and MERFISH validation experiments live in [`validation/sidd/`](validation/sidd/README.md), which has its own environment and pinned source dependencies (separate from the 3ct tutorial).

**1. Set up the validation environment and sources**

Use the original `amici-gpu` Conda environment, or recreate an equivalent Python 3.11 environment using the [recorded package versions](validation/sidd/reproducibility/environment_versions.txt) (PyTorch 2.6.0+cu124 and scvi-tools 1.2.2 for the GPU runs). The [dependency lock](validation/sidd/requirements.lock.txt) is an additional environment reference, not an exact GPU lock; select a PyTorch build appropriate to your hardware.

From the repository root, with that environment active:

```bash
cd validation/sidd
conda activate amici-gpu

mkdir -p external
git clone https://github.com/azizilab/amici.git external/amici
git -C external/amici checkout --detach ea78c1854f8d7496b8da1a0e731accf6e0a3c21a
export PYTHONPATH="$PWD/external/amici/src${PYTHONPATH:+:$PYTHONPATH}"

# Restore the pinned batch-aware model and benchmark files.
bash experiments/carly_twoslice/setup_sources.sh
mkdir -p external/carly_batch_correction
cp experiments/carly_twoslice/vendor/amici_batch.py external/carly_batch_correction/
```

If the upstream checkout already exists, skip the clone and verify its revision. See [source versions](validation/sidd/reproducibility/source_versions.txt) and [input checksums](validation/sidd/reproducibility/input_hashes.sha256).

**2. Restore the benchmark inputs**

The large H5AD inputs and model checkpoints are not included in GitHub. Restore the original inputs and manifests from the separately shared research artifacts, in these paths relative to `validation/sidd/`:

| Input | Relative path |
|---|---|
| Clean breast cancer benchmark | `data/raw/breast_cancer_42.h5ad` |
| PC1-shift input | `results/carly_pc1_amici_trial/shift_2_seed_0/carly_pc1_full.h5ad` |
| Log-normal σ = 1 input | `data/processed/sigma_cuda_sweep/lognormal_sigma_1_seed4101.h5ad` |
| Fixed splits | `results/clean_baseline/manifests/splits.csv` |
| Interaction rules | `results/clean_baseline/manifests/interactions.json` |

Compare the restored files with the [input checksums](validation/sidd/reproducibility/input_hashes.sha256) before attempting exact replication. The committed files under `results/published/` are result snapshots, not the live input/output directories.

**3. Train and score the original AMICI and dedicated baseline**

```bash
for seed in 21 42 99; do
    for dataset in clean pc1 lognormal_sigma1; do
        for variant in original baseline; do
            python scripts/breast_carly_baseline.py \
                --dataset "$dataset" --variant "$variant" \
                --seed "$seed" --score-interactions
        done
    done
done
```

The runner writes to `results/breast_carly_baseline/<dataset>/<variant>/seed_<seed>/`. Use `--smoke` for a separate two-epoch check, not for reporting results.

**4. Run the additional model and simulation comparisons**

Example for the batch baseline + residual centering ablation (`idea1`), with input centering disabled:

```bash
python scripts/repro_ablation.py \
    --dataset lognormal_sigma1 \
    --input data/processed/sigma_cuda_sweep/lognormal_sigma_1_seed4101.h5ad \
    --variant idea1 --seed 42 --epochs 400 --score-interactions
```

Repeat with seeds 21 and 99 and the matched `clean` and `pc1` conditions (the clean input is selected automatically). See the [ablation protocol and switches](validation/sidd/EXPERIMENTS.md). Output: `results/repro_ablation/`.

To reproduce the spatial-coherence experiment after restoring the clean and PC1 inputs:

```bash
python scripts/breast_final_prepare.py
bash scripts/run_breast_final.sh coherence 21 42 99
```

For the other architecture comparisons, run the `compare` and `compare_lognormal` stages; the `diagnostic` stage analyzes trained checkpoints. See the [stage runner](validation/sidd/scripts/run_breast_final.sh), [summary script](validation/sidd/scripts/breast_final_summary.py), and the following induction/diagnostic scripts (consult their arguments and data prerequisites):

| Purpose | Code |
|---|---|
| Log-normal magnitude sweep | [sigma_amici_sweep.py](validation/sidd/scripts/sigma_amici_sweep.py) |
| Global vs. cell-type-specific induction | [celltype_vs_gene_induction.py](validation/sidd/scripts/celltype_vs_gene_induction.py) |
| PC1 perturbations | [pc1_batch_induction.py](validation/sidd/scripts/pc1_batch_induction.py), [pc1_nonlinear_batch_v2.py](validation/sidd/scripts/pc1_nonlinear_batch_v2.py) |
| scVI latent-space perturbation | [scvi_latent_batch_induction.py](validation/sidd/scripts/scvi_latent_batch_induction.py) |
| Batch-strength diagnostics | [diagnose.py](validation/sidd/experiments/batch_validation/diagnose.py) |
| Architectural ablations | [repro_ablation.py](validation/sidd/scripts/repro_ablation.py), [repro_full_amicibatch.py](validation/sidd/scripts/repro_full_amicibatch.py) (mixed-batch caveat below) |

### Results

**Dedicated AMICIBaseline comparison.** Mean pooled average precision (AP) over three training seeds; each cell shows original AMICI → AMICIBaseline. Higher is better.

| Condition | Gene AP | Sender AP | Receiver AP |
|---|---:|---:|---:|
| Clean | 0.938 → 0.921 | 0.207 → 0.194 | 0.549 → 0.521 |
| PC1 shift | 0.912 → 0.929 | 0.259 → 0.329 | 0.548 → 0.625 |
| Log-normal σ = 1 | 0.903 → 0.909 | 0.211 → 0.212 | 0.595 → 0.657 |

The baseline improved mean interaction recovery under the PC1 perturbation; under the log-normal perturbation, the receiver gain was larger than the sender gain. Clean-data performance was not uniformly preserved. See the [full AP summary (including standard deviations)](validation/sidd/results/published/breast_final_validation/summary_AP.csv) and [architecture comparison figure](validation/sidd/results/published/breast_final_validation/figures/architecture_AP.png).

**Batch-effect strength and spatial structure.** The log-normal severity sweep increased mean within-cell-type batch ASW from 0.002 (clean) to 0.129 (σ = 2), while neighborhood inverse Simpson decreased from 1.922 to 1.320. Across three simulation seeds, global gene-specific effects produced mean batch ASW of 0.048 at σ = 1 versus 0.040 for cell-type-specific effects. Increasing same-batch neighbor fraction from 50% to 81% changed downstream behavior at matched perturbation magnitude: original AMICI sender AP went from 0.240 to 0.133 under random assignment, versus 0.240 to 0.289 under spatially coherent assignment. Batch-specific baselines tracked the known mean expression shifts (correlation 0.993 for PC1 and 0.964 for log-normal), but this did not guarantee improved interaction recovery.

- [Severity metrics](validation/sidd/results/published/batch_validation/lognormal_severity/metrics_summary.csv) and [global vs. cell-type aggregate](validation/sidd/results/published/batch_validation/global_vs_celltype_aggregate.csv)
- [Spatial-coherence audit](validation/sidd/results/published/breast_final_validation/coherence_audit.csv) and [coherence comparison figure](validation/sidd/results/published/breast_final_validation/figures/coherence_AP.png)
- [Shift attribution summary](validation/sidd/results/published/breast_final_validation/shift_attribution_summary.csv) and [PC1 shift figure](validation/sidd/results/published/breast_final_validation/figures/pc1_residual_shift.png)

**Residual-centering ablations.** Batch baseline + residual centering (`idea1`) can be evaluated independently of neighbor input centering; the effect varies by task and perturbation. The [per-run ablation results](validation/sidd/results/published/repro_ablation/) include reconstruction errors, AP and configurations. The `full_batch` and `full_no_residual` Xenium runs are exploratory because of the mixed-batch neighbor-centering issue described in Limitations; they are not used as evidence for the intended full architecture.

---

## 3. MERFISH

### The data

We use two adjacent mouse-brain MERFISH sections (Slice 8 and Slice 9, Mouse1) from the [SpaBEAT MERFISH dataset](https://zenodo.org/records/21319752). The prepared dataset contains 11,483 cells and 155 measured genes, split into 9,225 training, 1,129 validation and 1,129 test cells. Section identity is the batch label; no artificial batch effect is added. The within-cell-type diagnostics indicate weak observed section separation (mean batch ASW = 0.0032; neighborhood inverse Simpson = 1.937, with 2 indicating balanced local mixing). Section labels alone do not establish a technical batch effect.

### The experiment

We compare original AMICI and the full AMICIBatch architecture (batch-specific baseline, residual centering, and input centering) using training seeds 22, 38 and 42. Each receiver uses 50 different-cell-type, optimization-training neighbors from its own section; no cross-section edges are allowed. Batch profiles and final residual calibration use training cells only. The two models share the split and training settings: eight attention heads, batch size 128, learning rate 0.001, up to 50 epochs and early-stopping patience 20, with checkpoint selection by validation ELBO.

We measure held-out expression reconstruction MSE and cross-section consistency of attention-derived cell-type interaction rankings (Spearman correlation and top-10 overlap). These are agreement metrics rather than interaction ground-truth recovery. Architectural ablations also test the contributions of the batch baseline, residual centering and input centering.

### How to run it

Use the same validation environment and pinned sources described in Section 2. The following commands run from `validation/sidd/`.

**1. Download and prepare the two sections**

```bash
python experiments/merfish_real/download.py --out results/merfish_real/raw

python -m zipfile -e results/merfish_real/raw/MERFISH_converted.zip results/merfish_real/raw

python experiments/merfish_real/prepare.py \
    results/merfish_real/raw/MERFISH_converted/Slice_8/Slice_8_float32.h5ad \
    results/merfish_real/raw/MERFISH_converted/Slice_9/Slice_9_float32.h5ad \
    --slice-key slice_id --type-key ground_truth --coord-key spatial \
    --expression normalized --seed 22 --out results/merfish_real/data
```

This produces `results/merfish_real/data/pilot.h5ad`. The split stays fixed across the three training seeds.

**2. Train both models and evaluate**

```bash
for seed in 22 38 42; do
    python experiments/merfish_real/run_pair.py \
        --data results/merfish_real/data/pilot.h5ad \
        --out "results/merfish_real/seed${seed}" \
        --seed "$seed" --max-epochs 50 --device gpu

    python experiments/merfish_real/evaluate.py \
        --data results/merfish_real/data/pilot.h5ad \
        --run "results/merfish_real/seed${seed}" \
        --min-receivers 10 --top-k 10
done
```

Use `--device cpu` if needed. The `--audit-only` option checks data and graph constraints without training; `--smoke-test` is for short training checks in a separate output directory.

**3. Test residual centering independently (optional)**

```bash
for seed in 22 38 42; do
    python experiments/merfish_real/run_ablation.py \
        --data results/merfish_real/data/pilot.h5ad \
        --out "results/merfish_real/no_residual_seed${seed}" \
        --seed "$seed" --max-epochs 50 --device gpu \
        --variant no_residual_center \
        --baseline-run "results/merfish_real/seed${seed}"

    python experiments/merfish_real/evaluate.py \
        --data results/merfish_real/data/pilot.h5ad \
        --run "results/merfish_real/no_residual_seed${seed}" \
        --min-receivers 10 --top-k 10
done
```

The ablation runner also supports `baseline_only`, `no_baseline`, and `no_input_center`. For exact scripts and outputs, see [MERFISH experiment code](validation/sidd/experiments/merfish_real/) and [result snapshots](validation/sidd/results/published/merfish_real/).

### Results

Mean over three training seeds:

| Metric | Original AMICI | Full AMICIBatch |
|---|---:|---:|
| Held-out reconstruction MSE (lower is better) | 0.2646 | 0.2629 |
| Cross-section Spearman correlation (71 comparable cell-type pairs) | 0.480 | 0.778 |
| Top-10 interaction overlap | 50.0% | 63.3% |

The full model achieved slightly lower reconstruction MSE and greater rank consistency across the two sections. These findings show improved consistency in this dataset, not verified removal of technical variation or improved biological interaction accuracy: there is no known interaction ground truth or clean counterfactual in MERFISH.

- [Three-seed metrics](validation/sidd/results/published/merfish_real/all_seed_metrics.csv)
- [MERFISH aggregate figure](validation/sidd/results/published/merfish_real/figures/aggregated_three_seed_metrics.png) ([SVG](validation/sidd/results/published/merfish_real/figures/aggregated_three_seed_metrics.svg))
- [Batch diagnostics](validation/sidd/results/published/batch_validation/merfish/metrics_summary.csv) and [per-cell-type diagnostics](validation/sidd/results/published/batch_validation/merfish/metrics_per_cell_type.csv)
- [Ablation results](validation/sidd/results/published/merfish_real/)

---

## Limitations

- AMICIBaseline estimates a per-batch, per-cell-type mean offset. It cannot fully remove arbitrary multiplicative, nonlinear or cell-state-dependent technical variation, and group means may also contain true biological differences.
- AMICIBaseline alone does not center the residual. The residual-centering ablation tests whether constraining its group mean helps; gains depend on the dataset and evaluation task.
- **Mixed-batch neighborhood implementation:** the historical full AMICIBatch input-centering code assigns the receiver's batch label to all its senders. In the mixed-batch Xenium PC1 graph, about 49.9% of edges cross batches and every receiver has at least one cross-batch neighbor. Therefore the `full_batch` and `full_no_residual` results are provisional for this setting. The `idea1` ablation avoids this issue by disabling input centering, and MERFISH uses within-section graphs. A corrected implementation must use each sender's actual batch label. See [experiment notes](validation/sidd/EXPERIMENTS.md).
- The Xenium benchmark uses simulated batches within one tissue and three training seeds, not independent biological replicates. Known synthetic interaction labels support controlled evaluation but do not establish performance on patient-to-patient technical variation.
- MERFISH has no clean counterfactual or known interactions; improved cross-section agreement could also suppress real section-specific differences. The two sections are from one mouse, and the three training seeds are not independent donors.
- Exact validation reruns require the original input artifacts, environment and pinned external model sources. Published metric snapshots and configurations are available in [`validation/sidd/results/published/`](validation/sidd/results/published/); see the [reproducibility directory](validation/sidd/reproducibility/) for checksums and source versions.

## Contributors

| Name | Contributions |
|---|---|
| [Name 1] | [e.g., model implementation, 3ct synthetic benchmark] |
| [Name 2] | [e.g., Xenium analysis] |
| [Name 3] | [e.g., MERFISH analysis] |

## References

- Hong, J., Desai, K., et al. AMICI: Attention Mechanism Interpretation of Cell–cell Interactions. *bioRxiv* (2025). doi:10.1101/2025.09.22.677860
- 10x Genomics. Fresh 68k PBMCs (Donor A). [citation]
- Xenium breast cancer benchmark: [dataset provenance and source identifiers](validation/sidd/configs/dataset_provenance.json).
- SpaBEAT. MERFISH dataset (Mouse1, Slice 8 and Slice 9). [Zenodo record 21319752](https://zenodo.org/records/21319752).

## Acknowledgments

This project builds on the [AMICI codebase](https://github.com/azizilab/amici) (CC BY-NC 4.0); `amici_benchmark/` holds the authors' benchmark scripts, unmodified. [Thank course staff / TAs as appropriate.]
