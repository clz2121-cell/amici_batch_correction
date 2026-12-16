# Batch-Aware AMICI: Batch Correction for Spatial Cell–Cell Interaction Inference

BMCS 4480 Final Project — Columbia University, Fall 2026
Team: [Name 1], [Name 2], [Name 3]

## Overview

[AMICI](https://github.com/azizilab/amici) (Attention-Mechanism Interpretation of Cell–cell Interactions) is an interpretable, attention-based model that infers cell–cell interactions from single-cell-resolution spatial transcriptomics data. A receiver cell attends to its neighboring sender cells, and the attention-weighted combination of their influences explains how the receiver's expression departs from its cell-type baseline.

When AMICI is trained on several tissue slices at once, all slices share the same cell-type baselines. Technical differences between slices (batch effects) then have nowhere to go except the neighborhood residual, so the model can mistake them for cell–cell interactions.

This project extends AMICI with a **per-batch baseline mean**. The per-batch baseline absorbs technical shifts between slices, which leaves the attention-based residual to capture neighborhood-driven biology.

**What this repo contains:**
- A batch-aware AMICI variant (`AMICIBaseline`)
- A semi-synthetic benchmark (built on AMICI's PBMC benchmark) with controlled, induced batch effects
- Comparisons of AMICI and AMICIBaseline on clean vs. batch-affected data across 5 dataset seeds (40–44)
- Application to real multi-sample data: Xenium breast cancer and MERFISH

## Repository structure

```
amici-batch-correction/
├── src/amici_batch/     # model, simulation, metrics, data loading, plotting
├── configs/             # one YAML config per experiment
├── scripts/             # data generation, sweeps, training, evaluation
├── notebooks/           # exploration and final figure notebooks
├── data/                # one subfolder per dataset (3ct/, xenium/, merfish/); see data/README.md
├── results/
│   ├── metrics/         # per-run metric CSVs (tracked)
│   ├── figures/         # figures used in the report (tracked)
│   └── raw/             # checkpoints and large outputs (not tracked)
└── report/              # proposal and final report
```

## Installation

```bash
git clone https://github.com/[org]/amici-batch-correction.git
cd amici-batch-correction

conda env create -f environment.yml
conda activate amici-batch
pip install -e .
```

Tested with Python 3.11, PyTorch 2.15.0 (CPU build), amici-st (commit `12e016d`), and scvi-tools 1.2.2. The exact package set from our VM is in `requirements-lock.txt`.

## Data

The generated datasets are not stored in git. You can either download the datasets we used from Google Drive, or regenerate them with the scripts in `data/3ct/`. Both options are described in [`data/3ct/README.md`](data/3ct/README.md).

The semi-synthetic datasets are built from the **10x Genomics Fresh 68k PBMC** dataset, which the generation script downloads automatically.

| Dataset | Use | Source |
|---|---|---|
| 3-cell-type two-slice (semi-synthetic) | Main benchmark, clean vs. induced batch effect | [`data/3ct/`](data/3ct/README.md) |
| Xenium breast cancer | Real-data application | `data/xenium/` |
| MERFISH [tissue] | Real-data application | `data/merfish/` |

## Quick start

Generate one clean two-slice dataset and induce a batch effect in slice B (run from the repo root):

```bash
python data/3ct/generate_two_slice.py --seed 40
python data/3ct/induce_batch.py data/3ct/generated/3ct_twoslice_40.h5ad
```

This writes `data/3ct/generated/3ct_twoslice_40.h5ad` (clean) and `data/3ct/generated/3ct_twoslice_40_induced.h5ad` (batch effect). To make another dataset, rerun both commands with a different `--seed`.

We ran the experiments on 5 dataset seeds: 40, 41, 42, 43, 44.

Train and evaluate both models on a dataset (seed 40 shown). The induced runs reuse the clean run's ground truth, so the batch effect isn't built into the "truth":

```bash
# 1. original AMICI, clean data
python experiments/3ct/run_amici_pipeline.py data/3ct/generated/3ct_twoslice_40.h5ad \
    --name 3ct_twoslice --seed 40

# 2. original AMICI, induced data
python experiments/3ct/run_amici_pipeline.py data/3ct/generated/3ct_twoslice_40_induced.h5ad \
    --name 3ct_twoslice_induced --seed 40 --gt-from results/3ct/3ct_twoslice_40

# 3. AMICIBaseline, induced data
python experiments/3ct/run_amici_baseline.py data/3ct/generated/3ct_twoslice_40_induced.h5ad \
    --name 3ct_twoslice_induced_baseline --seed 40 --model baseline \
    --gt-from results/3ct/3ct_twoslice_40
```

Each run writes to `results/3ct/<name>_<seed>/`, including a `summary.csv` with the AUPRC for the gene, neighbor-interaction and receiver-subtype tasks. Always pass `--seed`: it's only used in folder names, and it defaults to 40.

## Experiments

| Experiment | Config | Description |
|---|---|---|
| Base semi-synthetic | `semisynthetic_base.yaml` | AMICI benchmark, clean vs. induced batch effect |
| 5 cell types, 2 slices | `semisynthetic_5ct_2slice.yaml` | 5 cell types, 5 ground-truth interactions, two slices |
| Missing cell type | `missing_celltype.yaml` | One cell type present in only one slice (batch–composition confounding) |
| Simulation-choice ablation | `sim_choice_ablation.yaml` | PC1 shift vs. log-multiplicative; global vs. per-cell effects |
| Xenium breast cancer | `xenium_breast.yaml` | Real multi-sample data |
| MERFISH | `merfish.yaml` | Real multi-sample data |

**Batch-effect simulation:** By default, a batch effect is induced by shifting each slice's cells along the first principal component of expression by a random amount. See `src/amici_batch/simulate.py` for the alternatives.

**Evaluation metrics:** [List the ones you report, e.g., ground-truth interaction recovery (AUPRC), length-scale estimation error, gene-program overlap, test reconstruction loss.]

**Hyperparameters:** Sweeps cover `end_attention_penalty`, `epoch_start`/`epoch_end`, and `value_l1_penalty_coef`, following AMICI's recommendations. Final values are in each config.

## Reproducing the report figures

| Figure | Command / notebook |
|---|---|
| Fig. 1 — [description] | `notebooks/02_semisynthetic_results.ipynb` |
| Fig. 2 — [description] | `notebooks/02_semisynthetic_results.ipynb` |
| Fig. 3 — [description] | `notebooks/03_real_data_xenium.ipynb` |
| Fig. 4 — [description] | `notebooks/04_real_data_merfish.ipynb` |

## Results summary

[2–4 sentences, filled in once the results are final, e.g.: "On induced batch effects, AMICIBaseline recovers X of Y ground-truth interactions vs. Z for AMICI, averaged over 5 dataset seeds..."]

## Limitations

- [e.g., The per-batch baseline assumes the batch effect is a shift in mean expression; batch effects that are multiplicative or specific to a cell type may not be fully corrected.]
- [e.g., When batch is confounded with tissue composition (missing-cell-type setting), ...]

## Contributors

| Name | Contributions |
|---|---|
| [Name 1] | [e.g., model implementation, semi-synthetic benchmark] |
| [Name 2] | [e.g., Xenium analysis] |
| [Name 3] | [e.g., MERFISH analysis] |

## References

- Hong, J., Desai, K., et al. AMICI: Attention Mechanism Interpretation of Cell–cell Interactions. *bioRxiv* (2025). doi:10.1101/2025.09.22.677860
- [Xenium dataset citation]
- [MERFISH dataset citation]
- [10x Genomics PBMC 68k citation]

## Acknowledgments

This project builds on the [AMICI codebase](https://github.com/azizilab/amici) (CC BY-NC 4.0). [Thank course staff / TAs as appropriate.]