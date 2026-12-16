"""
UMAP of the two slices (batches) of a two-slice dataset, colored by batch, cell type and subtype.

    python data/3ct/umap_batches.py data/3ct/generated/3ct_twoslice_40.h5ad
    python data/3ct/umap_batches.py data/3ct/generated/3ct_twoslice_40.h5ad data/3ct/generated/3ct_twoslice_40_induced.h5ad   # side by side

For each dataset it computes PCA -> 15-NN graph -> UMAP on adata.X (the log-normalized
expression AMICI trains on), and makes one row of panels:
    batch (A vs B) | cell type (leiden) | interacting subtypes (*_sub1)

It also prints a batch-mixing score per cell type: the fraction of each cell's 15 nearest
neighbors (in PCA space) that come from the OTHER slice. With two equal-sized slices and no batch
effect this is about 0.5; a batch effect pushes it toward 0.

Output: <first dataset name>_umap.png next to the first dataset (or --out).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

BATCH_COLORS = {"A": "#4C72B0", "B": "#C44E52"}
CT_COLORS = {"3": "#4C72B0", "0": "#DD8452", "2": "#55A868"}
SUB1_COLORS = ["#C44E52", "#8172B3", "#937860", "#DA8BC3"]


def embed(path, n_pcs, n_neighbors, seed):
    adata = sc.read_h5ad(path)
    for c in ("batch", "leiden", "subtype"):
        adata.obs[c] = adata.obs[c].astype(str).astype("category")
    print(f"\n{Path(path).name}: {adata.n_obs} cells x {adata.n_vars} genes")
    sc.pp.pca(adata, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs, random_state=seed)
    sc.tl.umap(adata, random_state=seed)
    return adata


def batch_mixing(adata):
    """Fraction of each cell's kNN (from the graph sc.pp.neighbors built) that is in the other slice."""
    conn = adata.obsp["distances"].tocsr()
    batch = adata.obs["batch"].astype(str).values
    other = np.zeros(adata.n_obs)
    for i in range(adata.n_obs):
        nbrs = conn.indices[conn.indptr[i]:conn.indptr[i + 1]]
        other[i] = np.mean(batch[nbrs] != batch[i]) if len(nbrs) else np.nan
    df = pd.DataFrame({"cell_type": adata.obs["leiden"].astype(str).values, "other_slice_frac": other})
    out = df.groupby("cell_type")["other_slice_frac"].mean()
    out["all"] = df["other_slice_frac"].mean()
    return out


def scatter(ax, xy, mask, color, label, size):
    ax.scatter(xy[mask, 0], xy[mask, 1], s=size, c=color, label=label, linewidths=0, rasterized=True)


def plot_row(axes, adata, title, size, rng):
    xy = adata.obsm["X_umap"]
    order = rng.permutation(adata.n_obs)  # random draw order so one batch doesn't hide the other
    xy = xy[order]
    batch = adata.obs["batch"].astype(str).values[order]
    leiden = adata.obs["leiden"].astype(str).values[order]
    subtype = adata.obs["subtype"].astype(str).values[order]

    ax = axes[0]
    ax.scatter(xy[:, 0], xy[:, 1], s=size, c=[BATCH_COLORS.get(b, "#999999") for b in batch],
               linewidths=0, rasterized=True)
    for b, col in BATCH_COLORS.items():
        ax.scatter([], [], c=col, label=f"slice {b}")
    ax.set_title(f"{title}\nbatch")

    ax = axes[1]
    for ct in sorted(set(leiden)):
        scatter(ax, xy, leiden == ct, CT_COLORS.get(ct, "#999999"), f"cluster {ct}", size)
    ax.set_title("cell type")

    ax = axes[2]
    sub1s = sorted(s for s in set(subtype) if s.endswith("_sub1"))
    scatter(ax, xy, ~np.isin(subtype, sub1s), "#DDDDDD", "other", size)
    for s, col in zip(sub1s, SUB1_COLORS):
        scatter(ax, xy, subtype == s, col, s, size * 1.5)
    ax.set_title("interacting receivers")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP1")
        ax.set_ylabel("UMAP2")
        ax.legend(markerscale=4 if ax is not axes[0] else 1, fontsize=8, loc="best", frameon=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", help="one or more two-slice .h5ad files (one row each)")
    p.add_argument("--n-pcs", type=int, default=30)
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--point-size", type=float, default=2.0)
    p.add_argument("--out", default=None, help="output .png (default: next to the first dataset)")
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Keep the kNN step's thread count within what numba allows (avoids a crash on some VMs)
    try:
        import numba

        sc.settings.n_jobs = max(1, int(numba.config.NUMBA_NUM_THREADS))
    except Exception:  # noqa: BLE001
        sc.settings.n_jobs = 1

    rng = np.random.default_rng(args.seed)
    n = len(args.datasets)
    fig, axes = plt.subplots(n, 3, figsize=(16, 5 * n), squeeze=False, constrained_layout=True)
    mixing = {}
    for row, path in enumerate(args.datasets):
        adata = embed(path, args.n_pcs, args.n_neighbors, args.seed)
        name = Path(path).stem
        mixing[name] = batch_mixing(adata)
        plot_row(axes[row], adata, name, args.point_size, rng)

    print("\nBatch mixing: fraction of each cell's neighbors from the OTHER slice")
    print("(~0.5 = slices fully mixed / no batch effect; toward 0 = slices separate)")
    print(pd.DataFrame(mixing).round(3).to_string())

    out = args.out or str(Path(args.datasets[0]).with_name(Path(args.datasets[0]).stem + "_umap.png"))
    fig.savefig(out, dpi=130)
    print(f"\nFigure -> {out}")


if __name__ == "__main__":
    main()