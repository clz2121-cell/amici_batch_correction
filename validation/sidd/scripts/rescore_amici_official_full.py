
#!/usr/bin/env python3
"""Lab-style full-dataset rescoring of existing AMICI sweep checkpoints.

This is NOT a reproduction of the lab's 30-run training sweep.
For distorted models, gene ground-truth labels come from clean data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "external/amici/benchmarks"))

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from amici import AMICI
from amici_benchmark_utils import (
    get_amici_gene_task_scores,
    get_amici_neighbor_interaction_scores,
    get_amici_receiver_subtype_scores,
)
from benchmark_utils import (
    get_receiver_gt_ranked_genes,
    get_interaction_gt_neighbor_classes,
)
from sigma_amici_sweep import (
    BASE, OUT, SEEDS, SIGMAS, baseline_check,
    clean_run_dir, dataset_path, run_dir, selected_heads, tag,
)

LAB_MD5 = "1e185c0bddb7795d30e8729d289ad8d3"


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ap_summary(table, scope=None):
    groups = [("pooled", table)]
    if scope:
        groups.extend((str(key), group) for key, group in table.groupby(scope, sort=False))
    rows = []
    for name, subset in groups:
        truth = subset["class"].astype(int).to_numpy()
        scores = subset["amici_scores"].astype(float).to_numpy()
        if not len(truth) or not np.isfinite(scores).all():
            raise ValueError(f"Missing or non-finite scores in {name}")
        rows.append({
            "scope": name,
            "AP": float(average_precision_score(truth, scores)) if truth.sum() else np.nan,
            "candidates": len(truth),
            "positives": int(truth.sum()),
        })
    return pd.DataFrame(rows)


def run(args):
    if args.seed not in SEEDS:
        raise ValueError(f"Seed must be one of {SEEDS}")

    clean_file = ROOT / "data/raw/breast_cancer_42.h5ad"
    if args.condition == "clean":
        if args.sigma is not None:
            raise ValueError("Do not specify --sigma for clean")
        data_file = clean_file
        model_dir = clean_run_dir(selected_heads(), args.seed) / "model"
        condition_name = "clean"
    else:
        if args.sigma not in SIGMAS:
            raise ValueError(f"Sigma must be one of {SIGMAS}")
        data_file = dataset_path(args.sigma)
        model_dir = run_dir(args.sigma, args.seed) / "model"
        condition_name = f"sigma_{tag(args.sigma)}"

    if not data_file.is_file():
        raise FileNotFoundError(data_file)
    if not (model_dir / "model.pt").is_file():
        raise FileNotFoundError(model_dir / "model.pt")

    checksum = md5_file(clean_file)
    print(f"Clean dataset MD5: {checksum}", flush=True)
    if checksum != LAB_MD5:
        print("NOTE: Dataset differs from the published lab benchmark.", flush=True)

    _, clean, _, _ = baseline_check()
    interactions = json.loads((BASE / "manifests/interactions.json").read_text())
    adata = clean if args.condition == "clean" else ad.read_h5ad(data_file)
    np.testing.assert_array_equal(clean.obs_names.to_numpy(), adata.obs_names.to_numpy())
    np.testing.assert_array_equal(clean.var_names.to_numpy(), adata.var_names.to_numpy())

    output = (OUT / "lab_style_full_dataset_rescoring" / condition_name / f"seed_{args.seed}")
    output.mkdir(parents=True, exist_ok=True)

    AMICI.setup_anndata(adata, labels_key="cell_type", coord_obsm_key="spatial", n_neighbors=50)
    model = AMICI.load(str(model_dir), adata=adata)
    model.module.eval()

    # Match the official AMICI model-selection reconstruction-loss call.
    test_indices = np.flatnonzero(
        adata.obs["train_test_split"].astype(str).to_numpy() == "test"
    )
    if len(test_indices) != 3455:
        raise ValueError(f"Expected 3455 test cells; got {len(test_indices)}")

    recon = model.get_reconstruction_error(adata, indices=test_indices, batch_size=128)
    test_loss = float(recon["reconstruction_loss"].detach().cpu().item())
    print(f"TEST RECONSTRUCTION LOSS: {test_loss:.6f}", flush=True)
    (output / "test_reconstruction.json").write_text(json.dumps({
        "condition": condition_name,
        "seed": args.seed,
        "n_test_cells": len(test_indices),
        "test_reconstruction_loss": test_loss,
    }, indent=2))

    print(f"Scoring {condition_name}, seed={args.seed}", flush=True)
    results = []

    if "gene" in args.tasks:
        gt_parts, pred_parts = [], []
        for name, rule in interactions.items():
            print(f"Gene task: {name}", flush=True)
            gt = get_receiver_gt_ranked_genes(
                clean, rule["receiver"], rule["interaction_subtype"],
                rule["neutral_subtype"], "subtype",
            )
            gt["interaction"] = name
            gt_parts.append(gt)
            pred = get_amici_gene_task_scores(
                model, adata, rule["sender"], rule["receiver"],
            )
            pred["interaction"] = name
            pred_parts.append(pred)

        gt = pd.concat(gt_parts, ignore_index=True)
        pred = pd.concat(pred_parts, ignore_index=True)
        gt["gene"] = gt["gene"].astype(str)
        pred["gene"] = pred["gene"].astype(str)
        scored = gt[["gene", "interaction", "class"]].merge(
            pred[["gene", "interaction", "amici_scores"]],
            on=["gene", "interaction"], validate="one_to_one",
        )
        if len(scored) != len(gt):
            raise ValueError("Gene candidate mismatch")
        scored.to_csv(output / "gene_scores.csv", index=False)
        summary = ap_summary(scored, "interaction")
        summary.insert(0, "task", "gene")
        results.append(summary)

    if "receiver" in args.tasks:
        print("Receiver task: all cells", flush=True)
        prediction = get_amici_receiver_subtype_scores(model, adata)
        gt = pd.DataFrame({
            "cell_idx": clean.obs_names.astype(str),
            "class": np.isin(
                clean.obs["subtype"].astype(str).to_numpy(),
                [r["interaction_subtype"] for r in interactions.values()],
            ).astype(int),
        })
        prediction["cell_idx"] = prediction["cell_idx"].astype(str)
        scored = gt.merge(
            prediction[["cell_idx", "amici_scores"]],
            on="cell_idx", validate="one_to_one",
        )
        if len(scored) != clean.n_obs:
            raise ValueError("Receiver candidate mismatch")
        scored.to_csv(output / "receiver_scores.csv", index=False)
        summary = ap_summary(scored)
        summary.insert(0, "task", "receiver")
        results.append(summary)

    if "sender" in args.tasks:
        if args.gitiii is None:
            raise ValueError("Sender task requires --gitiii with a GITIII neighbor-score CSV")
        print("Sender task: GITIII candidate intersection", flush=True)
        cols = ["cell_idx", "neighbor_idx"]
        candidates = pd.read_csv(
            args.gitiii, dtype={"cell_idx": str, "neighbor_idx": str},
        )
        if candidates.duplicated(cols).any():
            raise ValueError("Duplicate GITIII neighbor pairs")
        gt = get_interaction_gt_neighbor_classes(adata, interactions, "cell_type")
        pred = get_amici_neighbor_interaction_scores(model, adata)
        for df in (gt, pred):
            df[cols] = df[cols].astype(str)
        gt = gt.merge(candidates[cols], on=cols)
        scored = gt.merge(
            pred[cols + ["amici_scores"]], on=cols, validate="one_to_one",
        )
        if scored.empty:
            raise ValueError("Empty GITIII candidate intersection")
        scored.to_csv(output / "sender_scores.csv", index=False)
        summary = ap_summary(scored)
        summary.insert(0, "task", "sender")
        results.append(summary)

    table = pd.concat(results, ignore_index=True)
    table.insert(0, "condition", condition_name)
    table.insert(1, "seed", args.seed)
    table.to_csv(output / "AP_summary.csv", index=False)
    print("\nRESULTS", flush=True)
    print(table.to_string(index=False), flush=True)
    print(f"\nSaved results to: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True, choices=["clean", "sigma"])
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", nargs="+", default=["gene", "receiver"],
                        choices=["gene", "sender", "receiver"])
    parser.add_argument("--gitiii", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
