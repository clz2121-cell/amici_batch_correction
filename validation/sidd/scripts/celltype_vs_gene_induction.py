
#!/usr/bin/env python3
"""Matched gene-only and cell-type-specific batch simulation."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
from scipy.stats import poisson
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from umap import UMAP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "scripts"),
]

from amici_batch_effects.simulation import (
    count_layer, clean_targets, normalize_counts
)
from amici_batch_effects.visualization import select_cohort
from sigma_amici_sweep import dataset_path

OUT = ROOT / "results/celltype_global_comparison"
DATA = OUT / "datasets"
DATA.mkdir(parents=True, exist_ok=True)

SIM_SEEDS = [42, 43, 44]
SIGMAS = [0.5, 1.0]
METHODS = ["gene_global", "celltype_gene"]

# Original dataset
clean = ad.read_h5ad(
    ROOT / "data/raw/breast_cancer_42.h5ad"
)
assert clean.shape == (38845, 500)

counts = count_layer(clean)
targets = clean_targets(clean)

# Reuse the original technical batch assignment.
ref = ad.read_h5ad(dataset_path(1.0), backed="r")

try:
    np.testing.assert_array_equal(
        clean.obs_names, ref.obs_names
    )
    batch = ref.obs["technical_batch"].astype(
        str
    ).to_numpy().copy()
finally:
    ref.file.close()

assert set(batch) == {"A", "B"}

types = clean.obs["cell_type"].astype(str).to_numpy()
cell_types = sorted(np.unique(types))
type_ids = pd.Categorical(
    types, categories=cell_types
).codes

is_B = batch == "B"

# Identify nonzero count entries belonging to Batch B.
rows = np.repeat(
    np.arange(counts.shape[0]),
    np.diff(counts.indptr)
)

mask = is_B[rows]
gene_ids = counts.indices[mask]
celltype_ids = type_ids[rows[mask]]
original_values = counts.data[mask].astype(float)

# Fixed representative cohort for PCA and UMAP.
assignment = pd.DataFrame({
    "cell_id": clean.obs_names.astype(str),
    "cell_type": types,
    "technical_batch": batch,
})

cohort = select_cohort(
    assignment, n=4096, seed=42
)

cohort_types = types[cohort]
cohort_batch = batch[cohort]

X_clean = clean.X[cohort].toarray().astype(np.float32)

pca = PCA(
    n_components=35,
    svd_solver="randomized",
    random_state=42,
)
clean_pcs = pca.fit_transform(X_clean)


def dataset_path_new(method, sigma, seed):
    if method == "poisson_control":
        return DATA / f"poisson_control_sim{seed}.h5ad"

    tag = str(sigma).replace(".", "p")
    return DATA / f"{method}_sigma{tag}_sim{seed}.h5ad"


def simulate(method, sigma, seed, uniforms, z_global, z_type):

    path = dataset_path_new(method, sigma, seed)

    if path.exists():
        print("Already exists:", path.name, flush=True)
        return path

    if method == "poisson_control":
        z = np.zeros((len(cell_types), clean.n_vars))
    elif method == "gene_global":
        z = np.broadcast_to(
            z_global, (len(cell_types), clean.n_vars)
        )
    elif method == "celltype_gene":
        z = z_type
    else:
        raise ValueError(method)

    multipliers = np.exp(sigma * z)

    # Same gene effect for all Batch B cells of a given
    # cell type, but different vectors for different types.
    lam = (
        original_values
        * multipliers[celltype_ids, gene_ids]
    )

    # Shared Poisson uniforms control sampling variation
    # across methods and sigma strengths.
    sampled = poisson.ppf(uniforms, lam)

    if (
        not np.isfinite(sampled).all()
        or (sampled > np.iinfo(np.int32).max).any()
    ):
        raise ValueError("Invalid simulated counts")

    new_counts = counts.copy()
    new_counts.data[mask] = sampled.astype(np.int32)
    new_counts.eliminate_zeros()

    changed_rows = np.flatnonzero(
        np.asarray(
            (counts != new_counts).sum(axis=1)
        ).ravel() > 0
    )

    X = clean.X.tolil(copy=True)

    if len(changed_rows):
        X[changed_rows, :] = normalize_counts(
            new_counts[changed_rows],
            targets[changed_rows],
        )

    result = clean.copy()
    result.X = X.tocsr()
    result.layers["counts"] = new_counts

    result.obs["technical_batch"] = pd.Categorical(batch)

    result.uns["matched_batch_simulation"] = json.dumps({
        "method": method,
        "sigma": sigma,
        "simulation_seed": seed,
        "distorted_batch": "B",
        "normalization": "frozen clean targets, log1p",
        "sampling": "coupled Poisson inverse CDF",
    })

    # Validation: Batch A and source metadata unchanged.
    assert (
        result.X[~is_B] != clean.X[~is_B]
    ).nnz == 0

    assert (
        result.layers["counts"][~is_B]
        != counts[~is_B]
    ).nnz == 0

    np.testing.assert_array_equal(
        result.obs_names, clean.obs_names
    )
    np.testing.assert_array_equal(
        result.obsm["spatial"],
        clean.obsm["spatial"],
    )

    assert np.isfinite(result.X.data).all()

    result.write_h5ad(path, compression="gzip")

    print(
        "Saved:", path.name,
        "| changed cells:", len(changed_rows),
        flush=True,
    )

    return path


# Batch separation diagnostics
folds = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)


def evaluate(adata, method, sigma, seed):

    pc = pca.transform(
        adata.X[cohort].toarray().astype(np.float32)
    )

    records = []

    for ct in cell_types:

        idx = np.flatnonzero(types == ct)
        y = (batch[idx] == "B").astype(int)

        X = adata.X[idx].toarray().astype(np.float32)

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                solver="liblinear",
                max_iter=1000,
                random_state=42,
            ),
        )

        auc = cross_val_score(
            clf, X, y,
            cv=folds,
            scoring="roc_auc",
            n_jobs=1,
        )

        ct_mask = cohort_types == ct

        silhouette = silhouette_score(
            pc[ct_mask],
            (cohort_batch[ct_mask] == "B").astype(int),
            sample_size=min(1200, int(ct_mask.sum())),
            random_state=42,
        )

        selected_B = (
            ct_mask & (cohort_batch == "B")
        )

        displacement = np.linalg.norm(
            pc[selected_B] - clean_pcs[selected_B],
            axis=1,
        ).mean()

        B = idx[y == 1]
        shift = np.asarray(
            (adata.X[B] - clean.X[B]).mean(axis=0)
        ).ravel()

        records.append({
            "method": method,
            "sigma": sigma,
            "sim_seed": seed,
            "cell_type": ct,
            "batch_AUROC": float(auc.mean()),
            "batch_AUROC_sd": float(auc.std(ddof=1)),
            "batch_silhouette": float(silhouette),
            "mean_abs_expression_shift": float(
                np.abs(shift).mean()
            ),
            "mean_B_PCA_displacement": float(displacement),
        })

    return records


results = evaluate(clean, "clean", 0.0, -1)

# Generate three independent perturbation realizations.
for seed in SIM_SEEDS:

    rng_global = np.random.default_rng(
        np.random.SeedSequence([seed, 11])
    )
    rng_type = np.random.default_rng(
        np.random.SeedSequence([seed, 12])
    )
    rng_poisson = np.random.default_rng(
        np.random.SeedSequence([seed, 21])
    )

    z_global = rng_global.standard_normal(clean.n_vars)
    z_type = rng_type.standard_normal(
        (len(cell_types), clean.n_vars)
    )

    uniforms = rng_poisson.uniform(
        np.finfo(float).eps,
        1 - np.finfo(float).eps,
        len(original_values),
    )

    # Save actual random effects for reproducibility.
    np.savez_compressed(
        OUT / f"latent_effects_sim{seed}.npz",
        gene_global=z_global,
        celltype_gene=z_type,
        cell_types=np.asarray(cell_types),
    )

    jobs = [("poisson_control", 0.0)]
    jobs += [
        (method, sigma)
        for method in METHODS
        for sigma in SIGMAS
    ]

    for method, sigma in jobs:

        print(
            f"\nSimulating {method}, sigma={sigma}, seed={seed}",
            flush=True,
        )

        path = simulate(
            method, sigma, seed,
            uniforms, z_global, z_type,
        )

        simulated = ad.read_h5ad(path)

        results.extend(
            evaluate(simulated, method, sigma, seed)
        )

        del simulated


metrics = pd.DataFrame(results)

reference = metrics[
    metrics.method == "clean"
][["cell_type", "batch_AUROC"]].rename(
    columns={"batch_AUROC": "clean_AUROC"}
)

metrics = metrics.merge(
    reference, on="cell_type",
    validate="many_to_one",
)

metrics["delta_AUROC_vs_clean"] = (
    metrics["batch_AUROC"] - metrics["clean_AUROC"]
)

metrics.to_csv(
    OUT / "batch_metrics_all.csv", index=False
)

summary = (
    metrics[metrics.method != "clean"]
    .groupby(["method", "sigma", "cell_type"], as_index=False)
    .agg(
        AUROC_mean=("batch_AUROC", "mean"),
        AUROC_sd=("batch_AUROC", "std"),
        delta_AUROC=("delta_AUROC_vs_clean", "mean"),
        silhouette_mean=("batch_silhouette", "mean"),
        PCA_displacement=("mean_B_PCA_displacement", "mean"),
    )
)

summary.to_csv(
    OUT / "batch_metrics_summary.csv", index=False
)

print("\n=== MACROPHAGES AND DCIS ===")
print(
    summary[
        summary.cell_type.isin(["Macrophages", "DCIS"])
    ].round(4).to_string(index=False)
)


# Representative shared-reference UMAP:
# simulation seed 42, sigma 1.
reducer = UMAP(
    n_neighbors=15,
    min_dist=0.3,
    n_epochs=300,
    random_state=42,
    n_jobs=1,
)

clean_umap = reducer.fit_transform(clean_pcs)

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5),
    sharex=True, sharey=True,
)

views = [
    ("Clean", "clean"),
    ("Gene-only σ=1", "gene_global"),
    ("Cell-type × gene σ=1", "celltype_gene"),
]

for ax, (title, method) in zip(axes, views):

    uv = clean_umap.copy()

    if method != "clean":

        path = dataset_path_new(method, 1.0, 42)
        src = ad.read_h5ad(path, backed="r")

        try:
            selected = np.flatnonzero(
                cohort_batch == "B"
            )
            X = src.X[
                cohort[selected]
            ].toarray().astype(np.float32)
        finally:
            src.file.close()

        uv[selected] = reducer.transform(
            pca.transform(X)
        )

    for b, color in [
        ("A", "#4878a8"),
        ("B", "#d65f5f"),
    ]:
        idx = cohort_batch == b

        ax.scatter(
            uv[idx, 0],
            uv[idx, 1],
            s=4,
            color=color,
            alpha=0.6,
            linewidths=0,
            label=f"Batch {b}",
        )

    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])

axes[-1].legend()
fig.tight_layout()

fig.savefig(
    OUT / "matched_umap_sigma1_sim42.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)

print("\nComplete. Results saved to:", OUT)
