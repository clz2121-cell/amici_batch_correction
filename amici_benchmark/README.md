# AMICI benchmark code

This folder holds the parts of the AMICI authors' benchmark that our experiments use: model training plus the three downstream evaluation tasks (gene, neighbor interaction and receiver subtype). It is copied from [azizilab/amici](https://github.com/azizilab/amici), `benchmarks/` folder, at commit [`12e016d`](https://github.com/azizilab/amici/tree/12e016d31c3cb8457befef7d3ae258e83689e68e/benchmarks), which is the commit our environment installs. The AMICI code is licensed CC BY-NC 4.0.

You don't run these scripts directly. The experiment runners in `experiments/3ct/` call them in order, passing each one its inputs and outputs the way the authors' Snakemake pipeline would.

## Files

| File | Role |
|---|---|
| `train_amici_model.py` | Hyperparameter sweep + training; keeps the best model by test reconstruction loss |
| `amici_model_select.py` | Chooses which model class the scripts use (see below) |
| `gpu_utils.py` | Picks a free GPU |
| `benchmark_utils.py` | Ground-truth and precision-recall helpers |
| `amici_benchmark_utils.py` | Extracts AMICI's scores for each task |
| `gene_task/generate_gt_gene_scores.py` | Ground truth: genes that change in interacting receivers |
| `gene_task/generate_amici_scores.py` | AMICI's gene scores |
| `gene_task/generate_amici_pr.py` | Precision-recall / AUPRC |
| `neighbor_interaction_task/generate_gt_neighbor_interaction_scores.py` | Ground truth: which neighbor pairs interact |
| `neighbor_interaction_task/generate_amici_scores.py` | AMICI's neighbor-interaction scores |
| `receiver_subtype_task/generate_gt_receiver_subtype_scores.py` | Ground truth: which receivers are the interacting subtype |
| `receiver_subtype_task/generate_amici_scores.py` | AMICI's receiver-subtype scores |
| `receiver_subtype_task/generate_amici_pr.py` | Precision-recall / AUPRC |

The precision-recall for the neighbor-interaction task is computed by the experiment runner itself, so no `_pr.py` script is needed for that task.

## Other files

The rest of the folder is kept for completeness and isn't used by our experiments:

- **Comparison methods** (`generate_gitiii_*`, `generate_ncem_*`, `generate_nichede_*`, `generate_cgcom_*`): scoring and precision-recall scripts for the other cell-cell interaction methods in the AMICI paper.
- **Plotting** (`plot_boxplots.py`, `plot_pr_curves.py` in each task folder): the paper's own figure scripts.
- **`length_scale_task/`**: the paper's length-scale evaluation.
- **`*.bak`**: the AMICI authors' unmodified versions of the three `generate_amici_scores.py` scripts, kept for reference.

## Changes from the original

In `train_amici_model.py` and the three `generate_amici_scores.py` scripts, the line

```python
from amici import AMICI
```

was replaced with an import of `AMICI` from `amici_model_select.py`. This lets the same benchmark code run either the original model or a batch-aware one.

`amici_model_select.py` returns the original AMICI by default. It can also load a batch-aware `AMICIBatch` model, when the `AMICI_BATCH_KEY` environment variable is set, but none of the results in this repo use that option:

- **Original AMICI runs** (`experiments/3ct/run_amici_pipeline.py`) leave `AMICI_BATCH_KEY` unset, so the scripts use the original AMICI.
- **AMICIBaseline runs** (`experiments/3ct/run_amici_baseline.py --model baseline`) swap in `AMICIBaseline` from `models/baseline/` directly, so the scripts use it in place of AMICI.

Either way, both models are trained and evaluated by exactly the same scripts.

Apart from these four files, every script in this folder is identical to the AMICI repo at `12e016d`.