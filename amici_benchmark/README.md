# AMICI benchmark code

This folder holds the parts of the AMICI authors' benchmark that our experiments use: model training plus the three downstream evaluation tasks (gene, neighbor interaction and receiver subtype). It is copied from [azizilab/amici](https://github.com/azizilab/amici), `benchmarks/` folder, at commit [`12e016d`](https://github.com/azizilab/amici/tree/12e016d31c3cb8457befef7d3ae258e83689e68e/benchmarks), which is the commit our environment installs. The AMICI code is licensed CC BY-NC 4.0.

You don't run these scripts directly. The experiment runners in `experiments/` call them in order, passing each one its inputs and outputs the way the authors' Snakemake pipeline would.

## Files

| File | Role | Changed? |
|---|---|---|
| `train_amici_model.py` | Hyperparameter sweep + training; keeps the best model by test reconstruction loss | Yes (1 line, see below) |
| `amici_model_select.py` | Chooses which model class the scripts use (see below) | Ours, not in the AMICI repo |
| `gpu_utils.py` | Picks a free GPU | No |
| `benchmark_utils.py` | Ground-truth and precision-recall helpers | No |
| `amici_benchmark_utils.py` | Extracts AMICI's scores for each task | No |
| `gene_task/generate_gt_gene_scores.py` | Ground truth: genes that change in interacting receivers | No |
| `gene_task/generate_amici_scores.py` | AMICI's gene scores | Yes (1 line) |
| `gene_task/generate_amici_pr.py` | Precision-recall / AUPRC | No |
| `neighbor_interaction_task/generate_gt_neighbor_interaction_scores.py` | Ground truth: which neighbor pairs interact | No |
| `neighbor_interaction_task/generate_amici_scores.py` | AMICI's neighbor-interaction scores | Yes (1 line) |
| `receiver_subtype_task/generate_gt_receiver_subtype_scores.py` | Ground truth: which receivers are the interacting subtype | No |
| `receiver_subtype_task/generate_amici_scores.py` | AMICI's receiver-subtype scores | Yes (1 line) |
| `receiver_subtype_task/generate_amici_pr.py` | Precision-recall / AUPRC | No |

The precision-recall for the neighbor-interaction task is computed by the experiment runner itself, so no `_pr.py` script is needed for that task.

## Changes from the original

In `train_amici_model.py` and the three `generate_amici_scores.py` scripts, the line

```python
from amici import AMICI
```

was replaced with an import of `AMICI` from `amici_model_select.py`. This lets the same benchmark code run either the original model or a batch-aware one.

`amici_model_select.py` decides which class to use from environment variables:

| `AMICI_BATCH_KEY` | Model used |
|---|---|
| not set (default) | The original AMICI, unchanged |
| set (e.g. `batch`) | `AMICIBatch` from `amici_batch.py`, with the slice column given by this variable. Other settings: `AMICI_BATCH_VARIANT` (`both` by default, or `idea1`, `idea2`, `baseline`, `baseline_inputs`), `AMICI_BATCH_KAPPA` (default 10), and `AMICI_BATCH_DIR`, the folder holding `amici_batch.py` (default `~/batch_correction`) |

For the original AMICI runs, leave `AMICI_BATCH_KEY` unset. The AMICIBaseline runs don't use this switch: the experiment runner swaps in `AMICIBaseline` itself when given `--model baseline`.

Everything else in this folder is identical to the AMICI repo at `12e016d`.