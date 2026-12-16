# Results

The full results of our experiments are on Google Drive:

**https://drive.google.com/drive/folders/1s_hsilizDmAmHg-WZUAFvETheq6EpsXG?usp=drive_link**

To use them with this repo, download the folders into `results/3ct/`, the folder the experiment runners write to by default. Large files (trained models) are kept out of git, so the Drive folder is the complete copy.

## 3ct experiments

For each of the 5 dataset seeds (40, 41, 42, 43, 44), there are three runs, each in its own folder `results/3ct/<name>_<seed>/`:

| Folder | Model | Data | Made by |
|---|---|---|---|
| `3ct_twoslice_<seed>/` | Original AMICI | Clean | `experiments/3ct/run_amici_pipeline.py` |
| `3ct_twoslice_induced_<seed>/` | Original AMICI | Batch effect in slice B | `experiments/3ct/run_amici_pipeline.py --gt-from …` |
| `3ct_twoslice_induced_baseline_<seed>/` | AMICIBaseline | Batch effect in slice B | `experiments/3ct/run_amici_baseline.py --model baseline --gt-from …` |

Both induced runs use the clean run's ground truth (copied with `--gt-from`), so the batch effect isn't built into the "truth" they're scored against. The commands are in the root [`README.md`](../README.md).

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

To compare the models, read the `summary.csv` from each run folder. The neighbor-interaction AUPRC is computed over all AMICI neighbor pairs, so it's comparable across our runs but not directly to the number in the AMICI paper (see the note in `experiments/3ct/run_amici_pipeline.py`).