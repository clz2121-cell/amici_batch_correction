import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

p = argparse.ArgumentParser()
p.add_argument("--reference", required=True)
p.add_argument("--data", nargs="+", required=True)
p.add_argument("--batch-key", required=True)
p.add_argument("--type-key", required=True)
p.add_argument("--layer", default=None)
p.add_argument("--out", required=True)
p.add_argument("--max-per-group", type=int, default=300)
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)

# Use common cell identities and batch assignments.
ref = ad.read_h5ad(args.reference, backed="r")

obs = ref.obs[
    [args.batch_key, args.type_key]
].dropna().copy()

obs = obs.astype(str)
genes = ref.var_names.tolist()

ref.file.close()

batches = sorted(obs[args.batch_key].unique())
types = sorted(obs[args.type_key].unique())

if len(batches) != 2:
    raise ValueError(
        f"Expected two batches, found {batches}"
    )

# Balance the batches within every cell type.
selected = []

for ct in types:
    groups = [
        obs.index[
            (obs[args.type_key] == ct) &
            (obs[args.batch_key] == b)
        ].to_numpy()
        for b in batches
    ]

    n = min(
        args.max_per_group,
        *(len(g) for g in groups)
    )

    if n < 25:
        continue

    for g in groups:
        selected.extend(
            rng.choice(g, n, replace=False)
        )

if not selected:
    raise ValueError(
        "No cell types have sufficient cells in both batches."
    )

labels = obs.loc[selected].copy()
batch = labels[args.batch_key].to_numpy()
celltype = labels[args.type_key].to_numpy()

pd.crosstab(
    labels[args.type_key],
    labels[args.batch_key]
).to_csv(out / "sample_counts.csv")

datasets = []
matrices = []

for item in args.data:
    name, path = item.split("=", 1)
    a = ad.read_h5ad(path)

    if not set(selected).issubset(a.obs_names):
        raise ValueError(
            f"{name}: missing matched cells"
        )

    if set(genes) != set(a.var_names):
        raise ValueError(
            f"{name}: gene sets differ"
        )

    a = a[selected, genes]

    X = (
        a.layers[args.layer]
        if args.layer else a.X
    )

    if sp.issparse(X):
        X = X.toarray()

    X = np.asarray(X, dtype=np.float32)

    if not np.isfinite(X).all():
        raise ValueError(
            f"{name}: non-finite expression"
        )

    matrices.append(X)
    datasets.append(name)

    print(name, X.shape, flush=True)

# Fit one shared PCA across all conditions.
combined = np.vstack(matrices)

n_components = min(
    30, combined.shape[0] - 1,
    combined.shape[1]
)

Z = PCA(
    n_components=n_components,
    random_state=args.seed
).fit_transform(combined)

n = len(selected)
rows = []
summary = []

for j, (name, X) in enumerate(
    zip(datasets, matrices)
):
    z = Z[j*n:(j+1)*n]
    condition_rows = []

    for ct in np.unique(celltype):
        idx = celltype == ct
        zz = z[idx]
        xx = X[idx]
        bb = batch[idx]

        # Batch silhouette, conditional on cell type.
        asw = silhouette_score(zz, bb)

        # Local mixing: inverse Simpson index.
        k = min(30, len(zz) - 1)

        nn = NearestNeighbors(
            n_neighbors=k
        ).fit(zz)

        neighbors = nn.kneighbors(
            return_distance=False
        )

        p0 = (
            bb[neighbors] == batches[0]
        ).mean(axis=1)

        mixing = np.mean(
            1 / (p0**2 + (1-p0)**2)
        )

        # Standardized difference in mean expression.
        xa = xx[bb == batches[0]]
        xb = xx[bb == batches[1]]

        sd = xx.std(axis=0)
        valid = sd > 1e-8

        shift = (
            np.median(
                np.abs(
                    xa.mean(axis=0)[valid] -
                    xb.mean(axis=0)[valid]
                ) / sd[valid]
            )
            if valid.any() else np.nan
        )

        row = {
            "condition": name,
            "cell_type": ct,
            "n_cells": int(idx.sum()),
            "batch_ASW": asw,
            "knn_inverse_simpson": mixing,
            "median_standardized_shift": shift
        }

        rows.append(row)
        condition_rows.append(row)

    df = pd.DataFrame(condition_rows)

    summary.append({
        "condition": name,
        "mean_batch_ASW": df.batch_ASW.mean(),
        "mean_knn_inverse_simpson":
            df.knn_inverse_simpson.mean(),
        "mean_expression_shift":
            df.median_standardized_shift.mean(),
        "cell_type_ASW":
            silhouette_score(z, celltype)
            if len(np.unique(celltype)) > 1
            else np.nan
    })

pd.DataFrame(rows).to_csv(
    out / "metrics_per_cell_type.csv",
    index=False
)

summary = pd.DataFrame(summary)
summary.to_csv(
    out / "metrics_summary.csv", index=False
)

print(summary.to_string(index=False), flush=True)

# Fit a common embedding for visualization.
try:
    import umap

    E = umap.UMAP(
        n_neighbors=30,
        min_dist=0.3,
        random_state=args.seed
    ).fit_transform(Z)

    embedding_name = "UMAP"

except ImportError:
    E = Z[:, :2]
    embedding_name = "PCA"

fig, axes = plt.subplots(
    len(datasets), 2,
    figsize=(13, 5*len(datasets)),
    squeeze=False,
    sharex=True,
    sharey=True
)

for j, name in enumerate(datasets):
    xy = E[j*n:(j+1)*n]

    for col, lab in enumerate([batch, celltype]):
        ax = axes[j, col]

        for category in np.unique(lab):
            idx = lab == category

            ax.scatter(
                xy[idx, 0],
                xy[idx, 1],
                s=4,
                alpha=0.6,
                label=category
            )

        ax.set_title(
            f"{name} — "
            f"{'Batch' if col == 0 else 'Cell type'}"
        )

        ax.legend(
            fontsize=6,
            markerscale=2,
            loc="best"
        )

        ax.set_xlabel(f"{embedding_name} 1")
        ax.set_ylabel(f"{embedding_name} 2")

fig.tight_layout()
fig.savefig(
    out / "batch_celltype_embedding.png",
    dpi=220,
    bbox_inches="tight"
)

print("Saved outputs to:", out, flush=True)
