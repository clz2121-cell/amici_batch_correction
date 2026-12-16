# Results

The full results of our experiments are on Google Drive:

**https://drive.google.com/drive/folders/1s_hsilizDmAmHg-WZUAFvETheq6EpsXG?usp=drive_link**

The Drive folder is the complete copy. Trained models are large and are kept out of git.

## Folder structure

```
results/
└── 3ct/
    ├── original_AMICI/        # original AMICI
    │   ├── seed40/
    │   ├── seed41/
    │   ├── seed42/
    │   ├── seed43/
    │   └── seed44/
    └── baseline_AMICI/        # AMICIBaseline (per-batch baseline)
        ├── seed40/
        ├── ...
        └── seed44/
```

Each `seed<N>/` folder holds the runs for dataset seed N (the two-slice dataset made with `data/3ct/generate_two_slice.py --seed N`):

| Folder | Runs | Made by |
|---|---|---|
| `original_AMICI/seed<N>/` | Original AMICI on the clean data and on the induced data (batch effect in slice B) | `experiments/3ct/run_amici_pipeline.py` |
| `baseline_AMICI/seed<N>/` | AMICIBaseline on the induced data | `experiments/3ct/run_amici_baseline.py --model baseline` |

The induced runs are scored against the clean run's ground truth (copied with `--gt-from`), so the batch effect isn't built into the "truth". The commands are in the root [`README.md`](../README.md).

The runners write each run to `results/3ct/<name>_<seed>/` by default, e.g. `3ct_twoslice_induced_40/`. To write straight into this layout instead, pass `--results-dir`, for example `--results-dir results/3ct/original_AMICI/seed40`.

## What's in each run folder

| File | Contents |
|---|---|
| `summary.csv` | **The main result:** AUPRC for the gene, neighbor-interaction and receiver-subtype tasks, test reconstruction loss, the chosen hyperparameters and training seed, and (for AMICIBaseline runs) `model_class` |
| `ground_truth_genes.csv`, `ground_truth_neighbor_interactions.csv`, `ground_truth_receiver_subtypes.csv` | Ground truth for the three tasks |
| `amici_gene_task_scores.csv`, `amici_neighbor_interaction_scores.csv`, `amici_receiver_subtype_scores.csv` | The model's scores for each task |
| `amici_gene_task_pr.csv`, `amici_neighbor_interaction_task_pr.csv`, `amici_receiver_subtype_task_pr.csv` | Precision-recall curve and average precision (AUPRC) for each task |
| `amici_<name>_<seed>_mse_loss.txt` | Test reconstruction loss of the selected model |
| `model_params.json` | Hyperparameters of the selected model |
| `pipeline_config.json` | The settings the runner used for this run (dataset, sweep grid, epochs) |
| `saved_models/` | The trained model (`model.pt`) and the selected training seed. Not tracked in git |

To compare the models, read the `summary.csv` from each run folder: original AMICI clean vs. induced shows how much the batch effect hurts, and original AMICI induced vs. AMICIBaseline induced shows how much the per-batch baseline recovers. The neighbor-interaction AUPRC is computed over all AMICI neighbor pairs, so it's comparable across our runs but not directly to the number in the AMICI paper (see the note in `experiments/3ct/run_amici_pipeline.py`).