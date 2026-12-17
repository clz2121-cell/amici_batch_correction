
#!/usr/bin/env python3
"""Train and score AMICI on matched batch simulations."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "external/amici/benchmarks")
)
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import scanpy as sc
import pytorch_lightning as pl
import torch

from sklearn.metrics import average_precision_score

from amici import AMICI
from amici.callbacks import AttentionPenaltyMonitor

from amici_benchmark_utils import (
    get_amici_gene_task_scores,
    get_amici_receiver_subtype_scores,
)

from benchmark_utils import get_receiver_gt_ranked_genes

from sigma_amici_sweep import (
    BASE, clean_run_dir, selected_heads
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--kind",
    required=True,
    choices=[
        "clean", "poisson_control",
        "gene_global", "celltype_gene",
    ],
)
parser.add_argument("--sigma", type=float, default=1.0)
parser.add_argument("--sim-seed", type=int, default=42)
parser.add_argument("--train-seed", type=int, default=42)

args = parser.parse_args()

assert args.sim_seed in [42, 43, 44]
assert args.train_seed in [21, 42, 99]

if args.kind == "poisson_control":
    assert args.sigma == 0.0

if args.kind in ["gene_global", "celltype_gene"]:
    assert args.sigma in [0.5, 1.0]

OUT = ROOT / "results/celltype_global_comparison"

if args.kind == "clean":
    data_path = ROOT / "data/raw/breast_cancer_42.h5ad"
    model_dir = (
        clean_run_dir(selected_heads(), args.train_seed)
        / "model"
    )
    condition = "clean"

elif args.kind == "poisson_control":
    data_path = (
        OUT / "datasets"
        / f"poisson_control_sim{args.sim_seed}.h5ad"
    )
    condition = f"poisson_control_sim{args.sim_seed}"

else:
    tag = str(args.sigma).replace(".", "p")
    data_path = (
        OUT / "datasets"
        / f"{args.kind}_sigma{tag}_sim{args.sim_seed}.h5ad"
    )
    condition = (
        f"{args.kind}_sigma{tag}_sim{args.sim_seed}"
    )

if not data_path.exists():
    raise FileNotFoundError(data_path)

run_dir = (
    OUT / "amici_results"
    / condition
    / f"train_seed_{args.train_seed}"
)
run_dir.mkdir(parents=True, exist_ok=True)

if args.kind != "clean":
    model_dir = run_dir / "model"

# Train only when the model does not already exist.
if not (model_dir / "model.pt").exists():

    if args.kind == "clean":
        raise FileNotFoundError(
            f"Missing existing clean model: {model_dir}"
        )

    assert torch.cuda.is_available(), "CUDA unavailable"

    full = sc.read_h5ad(data_path)
    train = full[
        full.obs["train_test_split"].astype(str) == "train"
    ].copy()

    print(
        f"Training {condition}, seed={args.train_seed}",
        flush=True,
    )

    pl.seed_everything(args.train_seed)

    AMICI.setup_anndata(
        train,
        labels_key="cell_type",
        coord_obsm_key="spatial",
        n_neighbors=50,
    )

    model = AMICI(
        train,
        n_heads=10,
        value_l1_penalty_coef=1e-5,
    )

    model.train(
        max_epochs=400,
        batch_size=256,
        plan_kwargs={"lr": 1e-3},
        early_stopping=True,
        early_stopping_monitor="elbo_validation",
        early_stopping_patience=20,
        check_val_every_n_epoch=1,
        use_wandb=False,
        callbacks=[
            AttentionPenaltyMonitor(
                start_val=1e-6,
                end_val=1e-5,
                epoch_start=15,
                epoch_end=30,
                flavor="linear",
            ),
        ],
    )

    AMICI.setup_anndata(
        full,
        labels_key="cell_type",
        coord_obsm_key="spatial",
        n_neighbors=50,
    )

    model.save(str(model_dir), overwrite=True)

    del model, train, full

# Official full-dataset evaluation.
adata = sc.read_h5ad(data_path)
clean = sc.read_h5ad(
    ROOT / "data/raw/breast_cancer_42.h5ad"
)

np.testing.assert_array_equal(
    adata.obs_names, clean.obs_names
)
np.testing.assert_array_equal(
    adata.var_names, clean.var_names
)

AMICI.setup_anndata(
    adata,
    labels_key="cell_type",
    coord_obsm_key="spatial",
    n_neighbors=50,
)

model = AMICI.load(str(model_dir), adata=adata)
model.module.eval()

# Test reconstruction loss: lab's selection metric.
test_indices = np.flatnonzero(
    adata.obs["train_test_split"].astype(str).to_numpy()
    == "test"
)
assert len(test_indices) == 3455

loss = float(
    model.get_reconstruction_error(
        adata,
        indices=test_indices,
        batch_size=128,
    )["reconstruction_loss"].detach().cpu().item()
)

# Use clean biological labels for all conditions.
interactions = json.loads(
    (BASE / "manifests/interactions.json").read_text()
)

gt_parts = []
pred_parts = []

for name, rule in interactions.items():

    gt = get_receiver_gt_ranked_genes(
        clean,
        rule["receiver"],
        rule["interaction_subtype"],
        rule["neutral_subtype"],
        "subtype",
    )
    gt["interaction"] = name

    pred = get_amici_gene_task_scores(
        model,
        adata,
        rule["sender"],
        rule["receiver"],
    )
    pred["interaction"] = name

    gt_parts.append(gt)
    pred_parts.append(pred)

gt = pd.concat(gt_parts, ignore_index=True)
pred = pd.concat(pred_parts, ignore_index=True)

gt["gene"] = gt["gene"].astype(str)
pred["gene"] = pred["gene"].astype(str)

genes = gt[
    ["gene", "interaction", "class"]
].merge(
    pred[["gene", "interaction", "amici_scores"]],
    on=["gene", "interaction"],
    validate="one_to_one",
)

assert len(genes) == 1500

receiver_pred = get_amici_receiver_subtype_scores(
    model, adata
)

receiver_gt = pd.DataFrame({
    "cell_idx": clean.obs_names.astype(str),
    "class": np.isin(
        clean.obs["subtype"].astype(str).to_numpy(),
        [
            r["interaction_subtype"]
            for r in interactions.values()
        ],
    ).astype(int),
})

receiver_pred["cell_idx"] = (
    receiver_pred["cell_idx"].astype(str)
)

receivers = receiver_gt.merge(
    receiver_pred[["cell_idx", "amici_scores"]],
    on="cell_idx",
    validate="one_to_one",
)

assert len(receivers) == clean.n_obs


def get_ap(df):
    y = df["class"].astype(int).to_numpy()

    return (
        float(average_precision_score(y, df["amici_scores"]))
        if y.sum() else np.nan
    )


rows = [
    {"task": "gene", "scope": "pooled",
     "AP": get_ap(genes)},
    {"task": "receiver", "scope": "pooled",
     "AP": get_ap(receivers)},
]

for name, part in genes.groupby("interaction"):
    rows.append({
        "task": "gene",
        "scope": name,
        "AP": get_ap(part),
    })

result = pd.DataFrame(rows)

result["kind"] = args.kind
result["sigma"] = (
    0.0 if args.kind == "clean" else args.sigma
)
result["sim_seed"] = (
    -1 if args.kind == "clean" else args.sim_seed
)
result["train_seed"] = args.train_seed
result["test_reconstruction_loss"] = loss

result.to_csv(run_dir / "scores.csv", index=False)

print(result.to_string(index=False))
print("\nSaved:", run_dir / "scores.csv")
