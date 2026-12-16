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
- Comparisons of AMICI and AMICIBaseline on clean vs. batch-affected data across 10 dataset seeds
- Application to real multi-sample data: Xenium breast cancer and MERFISH

## Repository structure

```
amici-batch-correction/
├── src/amici_batch/     # model, simulation, metrics, data loading, plotting
├── configs/             # one YAML config per experiment
├── scripts/             # data generation, sweeps, training, evaluation
├── notebooks/           # exploration and final figure notebooks
├── data/                # not tracked; see data/README.md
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

Tested with Python [3.x], PyTorch [x.x], amici-st [x.x], scvi-tools [x.x]. A GPU is recommended but not required for the semi-synthetic experiments.

## Data

Datasets are not included in this repo. See `data/README.md` for download instructions.

| Dataset | Use | Source |
|---|---|---|
| Fresh 68k PBMCs (10x Genomics) | Base for semi-synthetic benchmark | [link] |
| Xenium breast cancer | Real-data application | [link] |
| MERFISH [tissue] | Real-data application | [link] |

Expected layout after download:
```
data/
├── pbmc68k/
├── xenium_breast/
└── merfish/
```

## Quick start

Generate one semi-synthetic dataset, induce a batch effect, and train both models:

```bash
python scripts/generate_data.py --config configs/semisynthetic_5ct_2slice.yaml --seed 0
python scripts/train.py --model amici          --config configs/semisynthetic_5ct_2slice.yaml --seed 0 --condition induced
python scripts/train.py --model amici_baseline --config configs/semisynthetic_5ct_2slice.yaml --seed 0 --condition induced
python scripts/evaluate.py --config configs/semisynthetic_5ct_2slice.yaml --seed 0
```

Run all 10 dataset seeds:

```bash
bash scripts/run_all_seeds.sh configs/semisynthetic_5ct_2slice.yaml
```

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

[2–4 sentences, filled in once the results are final, e.g.: "On induced batch effects, AMICIBaseline recovers X of Y ground-truth interactions vs. Z for AMICI, averaged over 10 dataset seeds..."]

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