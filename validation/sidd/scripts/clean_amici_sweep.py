#!/usr/bin/env python3
"""Clean AMICI sweep for siddu1324/amici-batch-effects.

Run from the root of the existing repository on the GPU VM.
Uses the same 38,845-cell dataset, 31,851/3,539/3,455 split,
fixed pretrained source commit, and neighbor-ablation gene AP as Stage 1.
Results are isolated under results/clean_cuda_sweep.

Hyperparameter selection: mean validation reconstruction loss across matched seeds.
Test gene AP is evaluated only AFTER selection; never used for tuning.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # use the current project scoring helpers
CONFIG = ROOT / "configs/clean_baseline.json"
BASE = ROOT / "results/clean_baseline"
OUT = ROOT / "results/clean_cuda_sweep"
HEADS = (10, 12, 14)
SEEDS = (21, 42, 99)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def run_dir(heads, seed):
    return OUT / f"heads_{heads}" / f"seed_{seed}"


def verify_inputs():
    import anndata as ad
    import torch

    cfg = json.loads(CONFIG.read_text())
    pin = subprocess.check_output(
        ["git", "-C", str(ROOT / "external/amici"), "rev-parse", "HEAD"], text=True
    ).strip()
    assert pin == cfg["amici_commit"], (pin, cfg["amici_commit"])
    datafile = ROOT / cfg["dataset"]
    assert datafile.is_file(), f"Dataset not found: {datafile}"
    assert sha256(datafile) == cfg["dataset_sha256"], "Clean dataset SHA256 mismatch"
    split_file = BASE / "manifests/splits.csv"
    gt_file = BASE / "ground_truth/gene_labels.csv"
    interactions_file = BASE / "manifests/interactions.json"
    for p in [split_file, gt_file, interactions_file]:
        assert p.is_file(), f"Missing reference artifact: {p}"
    splits = pd.read_csv(split_file, dtype={"cell_id": str})
    assert splits.split.value_counts().to_dict() == {
        "train": 31851, "validation": 3539, "test": 3455
    }, splits.split.value_counts().to_dict()
    adata = ad.read_h5ad(datafile)
    assert adata.shape == (38845, 500), adata.shape
    np.testing.assert_array_equal(splits.cell_id.to_numpy(), adata.obs_names.to_numpy())
    nontest = np.flatnonzero(adata.obs.train_test_split.astype(str).to_numpy() == "train")
    assert len(nontest) == 35390
    assert set(splits.split.to_numpy()[nontest]) == {"train", "validation"}
    assert torch.cuda.is_available(), "CUDA unavailable: verify env and nvidia-smi"
    print("Verified clean data SHA256, exact cell order, 31,851/3,539/3,455 split", flush=True)
    print("AMICI source commit:", pin, flush=True)
    print("CUDA:", torch.__version__, torch.cuda.get_device_name(0), flush=True)
    return cfg, adata, splits


def train_one(heads, seed):
    import pytorch_lightning as pl
    import scvi
    import torch
    from amici import AMICI
    from amici.callbacks import AttentionPenaltyMonitor
    from lightning.pytorch.callbacks import Callback
    from scvi import REGISTRY_KEYS

    class BatchSizeAudit(Callback):
        def __init__(self):
            self.observed = None

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if self.observed is None:
                self.observed = int(batch[REGISTRY_KEYS.X_KEY].shape[0])
                print("Actual AMICI train batch size:", self.observed, flush=True)

    assert heads in HEADS and seed in SEEDS
    target = run_dir(heads, seed)
    record_path = target / "training.json"
    if record_path.is_file():
        assert (target / "model/model.pt").is_file(), "Partial output; inspect before resuming"
        print("Already completed, skipping:", target)
        return
    assert not (target / "model/model.pt").exists(), "Checkpoint exists without metrics; inspect run"
    target.mkdir(parents=True, exist_ok=True)
    cfg, adata, splits = verify_inputs()
    nontest = np.flatnonzero(adata.obs.train_test_split.astype(str).to_numpy() == "train")
    fit = adata[nontest].copy()
    local = splits.split.to_numpy()[nontest]
    train = np.flatnonzero(local == "train")
    val = np.flatnonzero(local == "validation")
    assert (len(train), len(val)) == (31851, 3539)

    torch.set_num_threads(2)
    pl.seed_everything(seed, workers=True)
    scvi.settings.seed = seed
    scvi.settings.num_threads = 2
    AMICI.setup_anndata(fit, labels_key="cell_type", coord_obsm_key="spatial", n_neighbors=50)
    model = AMICI(fit, n_heads=heads, value_l1_penalty_coef=1e-5)

    print(f"Training heads={heads}, seed={seed} on T4", flush=True)
    audit = BatchSizeAudit()
    started = time.time()
    model.train(
        max_epochs=400,
        accelerator="gpu",
        devices=1,
        batch_size=256,
        external_indexing=[train, val, np.array([], dtype=int)],
        plan_kwargs={"lr": 1e-3},
        early_stopping=True,
        early_stopping_monitor="elbo_validation",
        early_stopping_patience=20,
        check_val_every_n_epoch=1,
        enable_progress_bar=True,
        use_wandb=False,
        callbacks=[AttentionPenaltyMonitor(
            start_val=1e-6, end_val=1e-5, epoch_start=15,
            epoch_end=30, flavor="linear"
        ), audit],
        default_root_dir=str(target / "trainer"),
        benchmark=False,
    )
    # Validation data were not used for gradient updates; test cells were excluded entirely.
    val_loss = float(model.get_reconstruction_error(
        fit, indices=val, batch_size=128
    )["reconstruction_loss"])
    assert np.isfinite(val_loss)
    model.save(target / "model", overwrite=False)
    history = pd.concat({k: v.iloc[:, 0] for k, v in model.history.items()}, axis=1)
    history.index.name = "epoch"
    history.to_csv(target / "loss_history.csv")
    write_json(record_path, {
        "heads": heads, "seed": seed, "validation_reconstruction_loss": val_loss,
        "completed_epochs": int(len(history)), "elapsed_seconds": time.time() - started,
        "dataset_sha256": cfg["dataset_sha256"], "amici_commit": cfg["amici_commit"],
        "train_cells": len(train), "validation_cells": len(val), "test_cells": 3455,
        "learning_rate": 1e-3, "requested_batch_size": 256,
        "actual_batch_size": audit.observed,
        "attention_penalty": [1e-6, 1e-5, 15, 30, "linear"],
        "value_l1_penalty": 1e-5, "n_neighbors": 50,
        "selection_policy": "validation reconstruction loss only; terminal state",
        "torch_version": torch.__version__,
    })
    print(f"FINISHED heads={heads} seed={seed}: validation loss={val_loss:.6f}", flush=True)


def sweep():
    verify_inputs()
    # Independent Python processes, preventing one run's GPU state from leaking into another.
    for heads in HEADS:
        for seed in SEEDS:
            args = [sys.executable, str(Path(__file__).resolve()), "train-one",
                    "--heads", str(heads), "--seed", str(seed)]
            print("RUN", " ".join(args), flush=True)
            subprocess.run(args, check=True, cwd=ROOT)
    print("All nine runs completed. Next: python scripts/clean_amici_sweep.py select")


def select():
    rows = []
    for heads in HEADS:
        for seed in SEEDS:
            path = run_dir(heads, seed) / "training.json"
            assert path.is_file(), f"Missing completed run: {path}"
            r = json.loads(path.read_text())
            assert r["heads"] == heads and r["seed"] == seed
            rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "validation_runs.csv", index=False)
    summary = (table.groupby("heads").validation_reconstruction_loss
               .agg(["mean", "std", "count"]).reset_index()
               .sort_values(["mean", "heads"]))
    summary.to_csv(OUT / "validation_by_heads.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ordered = summary.sort_values("heads")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(ordered.heads, ordered["mean"], yerr=ordered["std"],
                    marker="o", capsize=5)
        ax.set_xticks(list(HEADS))
        ax.set_xlabel("AMICI attention heads")
        ax.set_ylabel("Validation reconstruction loss (mean ± SD, 3 seeds)")
        ax.set_title("Clean-data hyperparameter sweep")
        fig.tight_layout()
        fig.savefig(OUT / "validation_sweep.png", dpi=180)
        plt.close(fig)
    except ImportError:
        print("matplotlib unavailable: CSV summaries saved without plot")
    best_heads = int(summary.iloc[0].heads)
    best_runs = table.loc[table.heads == best_heads]
    best_seed = int(best_runs.sort_values(
        ["validation_reconstruction_loss", "seed"]
    ).iloc[0].seed)
    write_json(OUT / "selection.json", {
        "selected_heads": best_heads,
        "reference_seed_by_validation_only": best_seed,
        "seeds_to_evaluate": list(SEEDS),
        "criterion": "minimum mean clean validation reconstruction loss across seeds",
        "selected_before_test_gene_ap": True,
        "note": "Report AP across all three matched seeds; do not select model using test AP",
    })
    print("\nValidation reconstruction loss by head count (lower is better):")
    print(summary.to_string(index=False))
    print(f"\nSelected heads={best_heads}; reference seed={best_seed} (validation-only)")
    print("Now run: python scripts/clean_amici_sweep.py score-selected")


def score_one(adata, splits, interactions, gene_labels, heads, seed):
    import torch
    from amici import AMICI
    from amici.interpretation import AMICIAblationModule
    from amici_batch_effects.benchmarks import gene_ranking, ap_and_curve

    target = run_dir(heads, seed)
    report = target / "gene_metrics.csv"
    if report.exists():
        print("Gene scores already present, skipping", target)
        return pd.read_csv(report)
    torch.set_num_threads(2)
    AMICI.setup_anndata(adata, labels_key="cell_type", coord_obsm_key="spatial", n_neighbors=50)
    model = AMICI.load(target / "model", adata=adata, accelerator="cpu", device="auto")
    model.module.eval()
    test_ids = set(splits.loc[splits.split == "test", "cell_id"])
    genes = []
    with torch.inference_mode():
        for interaction, rule in interactions.items():
            residual, obs = AMICIAblationModule._get_ct_residuals_for_ablated_head(
                model, rule["receiver"], adata=adata, ablate_heads=False
            )
            ablated, obs2 = AMICIAblationModule._get_ct_residuals_for_ablated_head(
                model, rule["receiver"], adata=adata, ablate_heads=False,
                ablated_neighbor_ct=rule["sender"]
            )
            np.testing.assert_array_equal(obs.values, obs2.values)
            receiver_ids = adata.obs_names[
                np.flatnonzero(adata.obs.cell_type.astype(str).to_numpy() == rule["receiver"])
            ]
            keep = np.isin(receiver_ids, list(test_ids))
            assert keep.sum() > 2, (interaction, int(keep.sum()))
            scores = gene_ranking(residual.values[keep], ablated.values[keep], obs.values[keep])
            genes.append(pd.DataFrame({
                "interaction": interaction, "gene": adata.var_names.to_numpy(dtype=str),
                "score": scores,
            }))
    scores = pd.concat(genes, ignore_index=True)
    scores = scores.merge(
        gene_labels[["interaction", "gene", "class"]], on=["interaction", "gene"],
        how="inner", validate="one_to_one"
    )
    assert len(scores) == 3 * adata.n_vars
    scores.to_csv(target / "gene_scores.csv", index=False)
    reports = []
    for scope, subset in [("pooled", scores), *[(n, scores.loc[scores.interaction == n])
                                                for n in interactions]]:
        row, _ = ap_and_curve(subset)
        reports.append({"heads": heads, "seed": seed, "scope": scope, **row})
    result = pd.DataFrame(reports)
    result.to_csv(report, index=False)
    print(result[["heads", "seed", "scope", "average_precision"]].to_string(index=False))
    del model
    return result


def score_selected():
    import anndata as ad

    selection_file = OUT / "selection.json"
    assert selection_file.exists(), "Run `select` after all nine training runs first"
    select_record = json.loads(selection_file.read_text())
    heads = int(select_record["selected_heads"])
    cfg, adata, splits = verify_inputs()
    interactions = json.loads((BASE / "manifests/interactions.json").read_text())
    gt = pd.read_csv(BASE / "ground_truth/gene_labels.csv", dtype={"gene": str})
    combined = []
    for seed in SEEDS:
        combined.append(score_one(adata, splits, interactions, gt, heads, seed))
    reports = pd.concat(combined, ignore_index=True)
    reports.to_csv(OUT / "gene_AP_selected_heads.csv", index=False)
    print("\nHeld-out gene AP by scope across the THREE selected-hyperparameter runs:")
    print(reports.groupby("scope").average_precision.agg(["mean", "std", "count"]).to_string())
    print("\nMyoepi gene AP may be undefined if its ground-truth labels contain no positives.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("sweep")
    p = sub.add_parser("train-one")
    p.add_argument("--heads", required=True, type=int)
    p.add_argument("--seed", required=True, type=int)
    sub.add_parser("select")
    sub.add_parser("score-selected")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.command == "preflight": verify_inputs()
    elif args.command == "train-one": train_one(args.heads, args.seed)
    elif args.command == "sweep": sweep()
    elif args.command == "select": select()
    elif args.command == "score-selected": score_selected()


if __name__ == "__main__":
    main()
