#!/usr/bin/env python3
"""Matched-seed AMICI log-normal batch-effect sweep.

Place alongside scripts/clean_amici_sweep.py in siddu1324/amici-batch-effects.
Run from the repository root on the Google Cloud NVIDIA T4 VM.

Design:
- Reuse the clean-selected heads and clean checkpoints (3 seeds).
- Freeze source data, original train/validation/test split, cell positions, ground truth.
- Use one fixed stratified technical Batch A/B assignment and simulation seed 4101.
- Distort Batch B count layer with factor exp(sigma * Z_gene); Poisson sampling
  uses coupled inverse-CDF uniforms across sigma settings.
- Sigma 0 is a *Poisson resampling control*, NOT the untouched clean dataset.
- Fresh models for each sigma x seed; same train hyperparameters as clean sweep.
- Select NO hyperparameters using test gene AP.
- Preserve all prior clean data, models and results.

Outputs:
  data/processed/sigma_cuda_sweep/lognormal_sigma_<tag>_seed4101.h5ad
  results/sigma_cuda_sweep/assignment.csv
  results/sigma_cuda_sweep/sigma_<tag>/seed_<seed>/{model,training.json,...}
  results/sigma_cuda_sweep/gene_AP_all.csv
  results/sigma_cuda_sweep/gene_AP_summary.csv
  results/sigma_cuda_sweep/paired_gene_AP_changes.csv
  results/sigma_cuda_sweep/gene_AP_vs_sigma.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from clean_amici_sweep import (  # same verified inputs and evaluation definitions
    BASE, CONFIG, OUT as CLEAN_OUT, SEEDS, run_dir as clean_run_dir,
    sha256, verify_inputs,
)
from amici_batch_effects.simulation import (
    assign_batches, clean_targets, make_simulation, sha256_file,
    validate_preservation,
)

DATA_OUT = ROOT / "data/processed/sigma_cuda_sweep"
OUT = ROOT / "results/sigma_cuda_sweep"
ASSIGNMENT_FILE = OUT / "assignment.csv"
SIM_CFG = ROOT / "configs/batch_simulation.json"
SIGMAS = (0.0, 0.5, 1.0, 1.5, 2.0)
SIM_SEED = 4101


def tag(sigma: float) -> str:
    return format(sigma, "g").replace(".", "p")


def parse_sigma(sigma: str | float) -> float:
    x = float(sigma)
    if x not in SIGMAS:
        raise ValueError(f"Sigma must be one of {SIGMAS}; got {x}")
    return x


def dataset_path(sigma: float) -> Path:
    return DATA_OUT / f"lognormal_sigma_{tag(sigma)}_seed{SIM_SEED}.h5ad"


def sidecar_path(sigma: float) -> Path:
    return OUT / "manifests" / f"lognormal_sigma_{tag(sigma)}_seed{SIM_SEED}.json"


def run_dir(sigma: float, seed: int) -> Path:
    return OUT / f"sigma_{tag(sigma)}" / f"seed_{seed}"


def dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n")


def selected_heads() -> int:
    path = CLEAN_OUT / "selection.json"
    if not path.is_file():
        raise FileNotFoundError("Run clean_amici_sweep.py select before sigma sweep")
    record = json.loads(path.read_text())
    heads = int(record["selected_heads"])
    if heads != 10:
        print(f"NOTE: clean selection currently says {heads} heads, not 10.")
    return heads


def baseline_check() -> tuple[dict, object, pd.DataFrame, dict]:
    cfg, clean, splits = verify_inputs()
    heads = selected_heads()
    for seed in SEEDS:
        d = clean_run_dir(heads, seed)
        assert (d / "training.json").is_file(), f"Missing clean training result: {d}"
        assert (d / "model/model.pt").is_file(), f"Missing clean checkpoint: {d}"
        assert (d / "gene_metrics.csv").is_file(), f"Missing clean gene scoring: {d}"
    source = json.loads(SIM_CFG.read_text())
    assert source["clean_sha256"] == cfg["dataset_sha256"]
    assert int(source["assignment_seed"]) == 20261027
    print(f"Clean selection: heads={heads}; seeds={list(SEEDS)}; clean checkpoints verified", flush=True)
    return cfg, clean, splits, source


def make_assignment(clean, splits, source: dict) -> pd.DataFrame:
    assignment = assign_batches(
        clean, splits, seed=int(source["assignment_seed"]),
        grid=tuple(source["spatial_grid"]),
        bounds=tuple(tuple(x) for x in source["spatial_bounds"]),
    )
    assert len(assignment) == clean.n_obs
    np.testing.assert_array_equal(assignment.cell_id, clean.obs_names)
    assert set(assignment.technical_batch) == {"A", "B"}
    if ASSIGNMENT_FILE.exists():
        previous = pd.read_csv(ASSIGNMENT_FILE, dtype={"cell_id": str})
        pd.testing.assert_frame_equal(previous, assignment, check_dtype=False)
    else:
        ASSIGNMENT_FILE.parent.mkdir(parents=True, exist_ok=True)
        assignment.to_csv(ASSIGNMENT_FILE, index=False)
    # If prior Stage-2 assignment was also copied to this VM, require equivalence.
    old = ROOT / "results/batch_simulation/manifests/batch_assignment.csv"
    if old.exists():
        prior = pd.read_csv(old, dtype={"cell_id": str})
        pd.testing.assert_frame_equal(prior, assignment, check_dtype=False)
    print("Fixed Batch A/B assignment:", assignment.technical_batch.value_counts().to_dict(), flush=True)
    return assignment


def prepare_one(sigma: float, clean=None, splits=None, source=None, assignment=None) -> Path:
    import anndata as ad

    sigma = parse_sigma(sigma)
    if clean is None:
        _, clean, splits, source = baseline_check()
    assert splits is not None and source is not None
    if assignment is None:
        assignment = make_assignment(clean, splits, source)
    destination = dataset_path(sigma)
    manifest = sidecar_path(sigma)
    if destination.exists() or manifest.exists():
        assert destination.is_file() and manifest.is_file(), "Partial prepared artifact: inspect before retrying"
        meta = json.loads(manifest.read_text())
        assert meta["sigma"] == sigma and meta["simulation_seed"] == SIM_SEED
        assert sha256(destination) == meta["dataset_sha256"], f"Distortion file changed: {destination}"
        assert sha256(ASSIGNMENT_FILE) == meta["assignment_sha256"]
        print("PREPARED (verified):", destination, flush=True)
        return destination

    target = clean_targets(clean)  # constant clean per-cell normalization totals
    assert target.shape == (clean.n_obs,)
    provenance = {
        "clean_dataset_sha256": json.loads(CONFIG.read_text())["dataset_sha256"],
        "assignment_seed": source["assignment_seed"],
        "assignment_sha256": sha256(ASSIGNMENT_FILE),
        "source_simulation": "src/amici_batch_effects/simulation.py",
        "simulation_seed": SIM_SEED,
    }
    simulated, parameters = make_simulation(
        clean, assignment, target, method="lognormal", strength=sigma,
        seed=SIM_SEED, provenance=provenance,
    )
    validate_preservation(clean, simulated, assignment, target)
    assert simulated.shape == clean.shape
    assert (simulated.X[assignment.technical_batch.to_numpy() == "A"] !=
            clean.X[assignment.technical_batch.to_numpy() == "A"]).nnz == 0
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    simulated.write_h5ad(destination)
    # Reload to ensure disk artifact matches basic metadata/shape.
    reloaded = ad.read_h5ad(destination)
    assert reloaded.shape == clean.shape
    np.testing.assert_array_equal(reloaded.obs_names, clean.obs_names)
    np.testing.assert_array_equal(reloaded.var_names, clean.var_names)
    dump(manifest, {
        "sigma": sigma, "simulation_seed": SIM_SEED,
        "sampling": "Poisson for Batch B, including sigma=0; common inverse-CDF uniforms across sigma",
        "clean_control": False, "batch_A_untouched": True,
        "assignment_seed": source["assignment_seed"],
        "assignment_sha256": sha256(ASSIGNMENT_FILE),
        "dataset": str(destination.relative_to(ROOT)),
        "dataset_sha256": sha256(destination),
        "clean_dataset_sha256": provenance["clean_dataset_sha256"],
        "parameters": parameters,
    })
    del reloaded, simulated
    print(f"PREPARED sigma={sigma}: {destination}", flush=True)
    return destination


def prepare() -> None:
    _, clean, splits, source = baseline_check()
    assignment = make_assignment(clean, splits, source)
    for sigma in SIGMAS:
        prepare_one(sigma, clean=clean, splits=splits, source=source, assignment=assignment)
    print("All five sigma datasets prepared. Sigma=0 is Poisson-only control, not untouched clean.")


def train_one(sigma: float, seed: int) -> None:
    import anndata as ad
    import torch
    import pytorch_lightning as pl
    import scvi
    from amici import AMICI
    from amici.callbacks import AttentionPenaltyMonitor
    from lightning.pytorch.callbacks import Callback
    from scvi import REGISTRY_KEYS

    sigma = parse_sigma(sigma)
    assert seed in SEEDS
    cfg, clean, splits, source = baseline_check()
    heads = selected_heads()
    path = prepare_one(sigma, clean=clean, splits=splits, source=source)
    meta = json.loads(sidecar_path(sigma).read_text())
    target = run_dir(sigma, seed)
    record = target / "training.json"
    if record.exists():
        assert (target / "model/model.pt").exists(), "Training JSON exists without checkpoint"
        prev = json.loads(record.read_text())
        assert prev["dataset_sha256"] == meta["dataset_sha256"]
        assert prev["heads"] == heads and prev["seed"] == seed and prev["sigma"] == sigma
        print(f"SKIP already trained sigma={sigma} seed={seed}", flush=True)
        return
    assert not (target / "model/model.pt").exists(), "Partial checkpoint without record: inspect before retry"
    target.mkdir(parents=True, exist_ok=True)
    distorted = ad.read_h5ad(path)
    assert distorted.shape == clean.shape
    np.testing.assert_array_equal(distorted.obs_names, clean.obs_names)
    np.testing.assert_array_equal(distorted.var_names, clean.var_names)
    nontest = np.flatnonzero(clean.obs.train_test_split.astype(str).to_numpy() == "train")
    fit = distorted[nontest].copy()
    local = splits.split.to_numpy()[nontest]
    train = np.flatnonzero(local == "train")
    val = np.flatnonzero(local == "validation")
    assert (len(train), len(val)) == (31851, 3539)

    class BatchSizeAudit(Callback):
        def __init__(self):
            self.observed = None

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if self.observed is None:
                self.observed = int(batch[REGISTRY_KEYS.X_KEY].shape[0])
                print("Actual AMICI train batch size:", self.observed, flush=True)

    torch.set_num_threads(2)
    pl.seed_everything(seed, workers=True)
    scvi.settings.seed = seed
    scvi.settings.num_threads = 2
    AMICI.setup_anndata(fit, labels_key="cell_type", coord_obsm_key="spatial", n_neighbors=50)
    model = AMICI(fit, n_heads=heads, value_l1_penalty_coef=1e-5)
    audit = BatchSizeAudit()
    started = time.time()
    print(f"TRAIN sigma={sigma} seed={seed} heads={heads}", flush=True)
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
            epoch_end=30, flavor="linear",
        ), audit],
        default_root_dir=str(target / "trainer"),
        benchmark=False,
    )
    val_loss = float(model.get_reconstruction_error(
        fit, indices=val, batch_size=128
    )["reconstruction_loss"])
    assert np.isfinite(val_loss)
    model.save(target / "model", overwrite=False)
    history = pd.concat({k: v.iloc[:, 0] for k, v in model.history.items()}, axis=1)
    history.index.name = "epoch"
    history.to_csv(target / "loss_history.csv")
    dump(record, {
        "sigma": sigma, "heads": heads, "seed": seed,
        "validation_reconstruction_loss": val_loss,
        "completed_epochs": len(history), "elapsed_seconds": time.time() - started,
        "dataset_sha256": meta["dataset_sha256"],
        "assignment_sha256": meta["assignment_sha256"],
        "clean_dataset_sha256": cfg["dataset_sha256"],
        "amici_commit": cfg["amici_commit"],
        "train_cells": len(train), "validation_cells": len(val), "test_cells": 3455,
        "max_epochs": 400, "early_stopping_patience": 20,
        "early_stopping_monitor": "elbo_validation",
        "learning_rate": 0.001,
        "requested_batch_size": 256, "actual_batch_size": audit.observed,
        "n_neighbors": 50, "value_l1_penalty": 1e-5,
        "attention_penalty": [1e-6, 1e-5, 15, 30, "linear"],
        "checkpoint_policy": "terminal post-early-stopping, matches clean sweep",
        "torch_version": torch.__version__,
    })
    print(f"FINISHED sigma={sigma} seed={seed}: validation loss={val_loss:.6f}", flush=True)


def sweep() -> None:
    baseline_check()
    prepare()
    for sigma in SIGMAS:
        for seed in SEEDS:
            command = [sys.executable, str(Path(__file__).resolve()), "train-one",
                       "--sigma", str(sigma), "--seed", str(seed)]
            print("RUN", " ".join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
    print("All 15 new runs completed. Next: python scripts/sigma_amici_sweep.py score")


def score_one(sigma: float, seed: int) -> pd.DataFrame:
    import anndata as ad
    import torch
    from amici import AMICI
    from amici.interpretation import AMICIAblationModule
    from amici_batch_effects.benchmarks import gene_ranking, ap_and_curve

    sigma = parse_sigma(sigma)
    _, clean, splits, _ = baseline_check()
    heads = selected_heads()
    target = run_dir(sigma, seed)
    record = target / "training.json"
    assert record.exists() and (target / "model/model.pt").exists(), f"Not trained: {target}"
    meta = json.loads(sidecar_path(sigma).read_text())
    assert json.loads(record.read_text())["dataset_sha256"] == meta["dataset_sha256"]
    report = target / "gene_metrics.csv"
    if report.exists():
        print("SKIP previously scored", target, flush=True)
        return pd.read_csv(report)
    adata = ad.read_h5ad(dataset_path(sigma))
    assert adata.shape == clean.shape
    torch.set_num_threads(2)
    AMICI.setup_anndata(adata, labels_key="cell_type", coord_obsm_key="spatial", n_neighbors=50)
    model = AMICI.load(target / "model", adata=adata, accelerator="cpu", device="auto")
    model.module.eval()
    test_ids = set(splits.loc[splits.split == "test", "cell_id"])
    interactions = json.loads((BASE / "manifests/interactions.json").read_text())
    gene_labels = pd.read_csv(BASE / "ground_truth/gene_labels.csv", dtype={"gene": str})
    tables = []
    with torch.inference_mode():
        for interaction, rule in interactions.items():
            residual, obs = AMICIAblationModule._get_ct_residuals_for_ablated_head(
                model, rule["receiver"], adata=adata, ablate_heads=False,
            )
            ablated, obs2 = AMICIAblationModule._get_ct_residuals_for_ablated_head(
                model, rule["receiver"], adata=adata, ablate_heads=False,
                ablated_neighbor_ct=rule["sender"],
            )
            np.testing.assert_array_equal(obs.values, obs2.values)
            recv_ids = adata.obs_names[np.flatnonzero(
                adata.obs.cell_type.astype(str).to_numpy() == rule["receiver"]
            )]
            keep = np.isin(recv_ids, list(test_ids))
            assert keep.sum() > 2
            scores = gene_ranking(residual.values[keep], ablated.values[keep], obs.values[keep])
            tables.append(pd.DataFrame({
                "interaction": interaction, "gene": adata.var_names.to_numpy(dtype=str),
                "score": scores,
            }))
    score_table = pd.concat(tables, ignore_index=True)
    score_table = score_table.merge(
        gene_labels[["interaction", "gene", "class"]],
        on=["interaction", "gene"], how="inner", validate="one_to_one",
    )
    assert len(score_table) == adata.n_vars * len(interactions)
    score_table.to_csv(target / "gene_scores.csv", index=False)
    metrics = []
    for scope, subset in [("pooled", score_table), *[
        (name, score_table.loc[score_table.interaction == name]) for name in interactions
    ]]:
        row, _ = ap_and_curve(subset)
        metrics.append({"condition": "poisson0" if sigma == 0 else "distorted",
                        "sigma": sigma, "heads": heads, "seed": seed, "scope": scope, **row})
    result = pd.DataFrame(metrics)
    result.to_csv(report, index=False)
    print(f"SCORED sigma={sigma} seed={seed}: pooled AP="
          f"{result.loc[result.scope == 'pooled','average_precision'].iloc[0]:.6f}", flush=True)
    return result


def summarize() -> None:
    heads = selected_heads()
    clean_file = CLEAN_OUT / "gene_AP_selected_heads.csv"
    assert clean_file.exists(), "Score clean selected-head models first"
    clean = pd.read_csv(clean_file)
    assert set(clean.seed) == set(SEEDS)
    clean = clean.assign(condition="clean", sigma=np.nan)
    all_tables = [clean]
    for sigma in SIGMAS:
        for seed in SEEDS:
            path = run_dir(sigma, seed) / "gene_metrics.csv"
            assert path.exists(), f"Missing scored result: {path}"
            all_tables.append(pd.read_csv(path))
    all_results = pd.concat(all_tables, ignore_index=True)
    all_results["heads"] = all_results["heads"].astype(int)
    assert all_results.heads.eq(heads).all()
    assert not all_results.duplicated(["condition", "sigma", "seed", "scope"]).any()
    OUT.mkdir(parents=True, exist_ok=True)
    all_results.to_csv(OUT / "gene_AP_all.csv", index=False)
    summary = (all_results.groupby(["condition", "sigma", "scope"], dropna=False)
               .average_precision.agg(["mean", "std", "count"]).reset_index())
    summary.to_csv(OUT / "gene_AP_summary.csv", index=False)

    clean_pairs = clean.set_index(["seed", "scope"])["average_precision"]
    poisson0 = all_results.loc[all_results.condition == "poisson0"].set_index(["seed", "scope"])["average_precision"]
    paired = []
    for _, row in all_results.loc[all_results.condition != "clean"].iterrows():
        k = (int(row.seed), row.scope)
        paired.append({
            "sigma": float(row.sigma), "seed": int(row.seed), "scope": row.scope,
            "ap": float(row.average_precision) if pd.notna(row.average_precision) else np.nan,
            "clean_ap": float(clean_pairs[k]) if pd.notna(clean_pairs[k]) else np.nan,
            "delta_vs_clean": (float(row.average_precision - clean_pairs[k])
                               if pd.notna(row.average_precision) and pd.notna(clean_pairs[k]) else np.nan),
            "poisson0_ap": float(poisson0[k]) if pd.notna(poisson0[k]) else np.nan,
            "delta_vs_poisson0": (float(row.average_precision - poisson0[k])
                                  if pd.notna(row.average_precision) and pd.notna(poisson0[k]) else np.nan),
        })
    pd.DataFrame(paired).to_csv(OUT / "paired_gene_AP_changes.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot = summary.loc[summary.scope == "pooled"]
    baseline = plot.loc[plot.condition == "clean"].iloc[0]
    distorted = plot.loc[plot.condition != "clean"].sort_values("sigma")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(baseline["mean"], color="gray", linestyle="--", label="Untouched clean mean AP")
    ax.fill_between([0, 2],
                    float(baseline["mean"] - baseline["std"]),
                    float(baseline["mean"] + baseline["std"]),
                    alpha=0.12, color="gray")
    ax.errorbar(distorted["sigma"].to_numpy(), distorted["mean"].to_numpy(),
                yerr=distorted["std"].fillna(0).to_numpy(), marker="o", capsize=4,
                label="Batch B Poisson sampled: log-normal sigma")
    ax.set(xlabel="Log-normal shift strength σ (σ=0 is Poisson-only)",
           ylabel="Held-out pooled gene average precision", title="AMICI gene AP across technical batch-effect strength")
    ax.set_xticks(SIGMAS)
    ax.set_ylim(0, 1)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "gene_AP_vs_sigma.png", dpi=200)
    plt.close(fig)
    print("Saved:", OUT / "gene_AP_all.csv", flush=True)
    print("Saved:", OUT / "gene_AP_summary.csv", flush=True)
    print("Saved:", OUT / "paired_gene_AP_changes.csv", flush=True)
    print("Saved:", OUT / "gene_AP_vs_sigma.png", flush=True)
    print("\nPooled held-out gene AP:")
    print(plot[["condition", "sigma", "mean", "std", "count"]].to_string(index=False))


def score() -> None:
    baseline_check()
    # New processes free each model's memory after scoring.
    for sigma in SIGMAS:
        for seed in SEEDS:
            command = [sys.executable, str(Path(__file__).resolve()), "score-one",
                       "--sigma", str(sigma), "--seed", str(seed)]
            print("RUN", " ".join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
    summarize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("prepare")
    t = sub.add_parser("train-one")
    t.add_argument("--sigma", type=float, choices=SIGMAS, required=True)
    t.add_argument("--seed", type=int, choices=SEEDS, required=True)
    sub.add_parser("sweep")
    s = sub.add_parser("score-one")
    s.add_argument("--sigma", type=float, choices=SIGMAS, required=True)
    s.add_argument("--seed", type=int, choices=SEEDS, required=True)
    sub.add_parser("score")
    sub.add_parser("summarize")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.command == "preflight":
        baseline_check()
    elif args.command == "prepare":
        prepare()
    elif args.command == "train-one":
        train_one(args.sigma, args.seed)
    elif args.command == "sweep":
        sweep()
    elif args.command == "score-one":
        score_one(args.sigma, args.seed)
    elif args.command == "score":
        score()
    elif args.command == "summarize":
        summarize()
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
