#!/usr/bin/env python3
"""Matched AMICI batch-effect diagnostics; does not modify h5ad or training outputs.

Run from the root of amici-batch-effects with the amici-gpu environment:
  python -u scripts/plot_sigma_umaps_corrected.py

Uses existing log1p-normalized AnnData.X, learns preprocessing and a UMAP
reference on CLEAN data, then maps each sigma into the SAME coordinates.
Quantifies within-cell-type A/B kNN mixing in reference PCA space.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from umap import UMAP

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sigma_cuda_sweep"
OUT = ROOT / "results" / "sigma_cuda_sweep" / "umaps_corrected"
CONDITIONS = [
    ("clean", None),
    ("sigma_0", "lognormal_sigma_0_seed4101.h5ad"),
    ("sigma_0p5", "lognormal_sigma_0p5_seed4101.h5ad"),
    ("sigma_1", "lognormal_sigma_1_seed4101.h5ad"),
    ("sigma_1p5", "lognormal_sigma_1p5_seed4101.h5ad"),
    ("sigma_2", "lognormal_sigma_2_seed4101.h5ad"),
]


def dense_x(adata):
    # IMPORTANT: adata.X is ALREADY normalized and log1p-transformed.
    # Never run normalize_total() or log1p() again here.
    x = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite expression values")
    return x


def labels(adata):
    if "cell_type" not in adata.obs:
        raise KeyError("Expected obs['cell_type']")
    return adata.obs["cell_type"].astype(str).to_numpy()


def within_type_mixing(z, batch, cell_types, k=30):
    """For each type, fraction of its k nearest cells from the other batch.

    Values near random-mixing expectation (~0.5 for balanced A/B) suggest
    mixing; values near zero indicate technical batch segregation.
    Computed in PCA space, NOT from UMAP coordinates.
    """
    records = []
    for ct in np.unique(cell_types):
        mask = cell_types == ct
        z_ct = z[mask]
        b_ct = batch[mask]
        n = len(b_ct)
        na = int(np.sum(b_ct == "A"))
        nb = int(np.sum(b_ct == "B"))
        if n <= 2 or not na or not nb:
            continue
        actual_k = min(int(k), n - 1)
        nn = NearestNeighbors(n_neighbors=actual_k + 1, n_jobs=2)
        neighbor_ids = nn.fit(z_ct).kneighbors(z_ct, return_distance=False)
        valid = neighbor_ids != np.arange(n)[:, None]  # omit self robustly
        cross = (b_ct[neighbor_ids] != b_ct[:, None]) & valid
        cross_fraction = cross.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
        expected = (2.0 * na * nb) / (n * (n - 1))
        centroid_distance = float(np.linalg.norm(z_ct[b_ct == "A"].mean(axis=0)
                                                 - z_ct[b_ct == "B"].mean(axis=0)))
        records.append({
            "cell_type": ct, "n_cells": n, "n_A": na, "n_B": nb,
            "k": actual_k, "observed_cross_batch_fraction": float(cross_fraction.mean()),
            "random_mixing_expected_fraction": expected,
            "mixing_ratio": float(cross_fraction.mean() / expected),
            "batch_centroid_distance_pca": centroid_distance,
        })
    return pd.DataFrame(records)


def save_panels(embeddings, celltypes, batch, outfile, title, label):
    # Same axes and the SAME cell identities in all six conditions.
    keys = [k for k, _ in CONDITIONS]
    allpoints = np.concatenate([embeddings[k] for k in keys], axis=0)
    mn = allpoints.min(axis=0)
    mx = allpoints.max(axis=0)
    pad = np.maximum((mx - mn) * 0.06, 0.1)
    extent = ((mn[0] - pad[0], mx[0] + pad[0]), (mn[1] - pad[1], mx[1] + pad[1]))
    cell_names = sorted(np.unique(celltypes))
    palette = plt.get_cmap("tab10")
    ct_colors = {ct: palette(i) for i, ct in enumerate(cell_names)}
    batch_colors = {"A": "#1f77b4", "B": "#ff7f0e"}
    fig, axes = plt.subplots(2, len(keys), figsize=(25, 8.0), sharex=True, sharey=True)
    for j, key in enumerate(keys):
        points = embeddings[key]
        ax = axes[0, j]
        for b in ("A", "B"):
            m = batch == b
            ax.scatter(points[m, 0], points[m, 1], s=0.7, c=batch_colors[b],
                       alpha=0.7, linewidths=0, rasterized=True)
        ax.set_title(f"{key} · batch", fontsize=11)
        ax.set_xlim(*extent[0]); ax.set_ylim(*extent[1]); ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax = axes[1, j]
        for ct in cell_names:
            m = celltypes == ct
            ax.scatter(points[m, 0], points[m, 1], s=0.7, c=[ct_colors[ct]],
                       alpha=0.7, linewidths=0, rasterized=True)
        ax.set_title(f"{key} · cell type", fontsize=11)
        ax.set_xlim(*extent[0]); ax.set_ylim(*extent[1]); ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
    handles_b = [Line2D([0], [0], marker="o", color="w", label=b,
                        markerfacecolor=batch_colors[b], markersize=7) for b in ("A", "B")]
    handles_ct = [Line2D([0], [0], marker="o", color="w", label=ct,
                         markerfacecolor=ct_colors[ct], markersize=7) for ct in cell_names]
    fig.legend(handles=handles_b, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.98), frameon=False)
    fig.legend(handles=handles_ct, loc="lower center", ncol=len(cell_names),
               bbox_to_anchor=(0.5, 0.008), frameon=False)
    fig.suptitle(title, fontsize=16, y=1.03)
    fig.text(0.5, 0.035, label, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95), h_pad=0.4, w_pad=0.4)
    fig.savefig(outfile, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-cells", type=int, default=12000,
                        help="Same seeded subset for plots in every condition; metrics use all cells")
    parser.add_argument("--pcs", type=int, default=30)
    parser.add_argument("--knn", type=int, default=30)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    clean_file = ROOT / "data/raw/breast_cancer_42.h5ad"
    required = [clean_file] + [DATA / filename for _, filename in CONDITIONS if filename]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required input datasets missing:\n" + "\n".join(missing))

    print("Reading unchanged clean dataset and matched technical batch assignment", flush=True)
    clean = sc.read_h5ad(clean_file)
    ctrl = sc.read_h5ad(DATA / CONDITIONS[1][1])
    if "technical_batch" not in ctrl.obs:
        raise KeyError("Expected obs['technical_batch'] in sigma=0 control")
    if not clean.obs_names.equals(ctrl.obs_names) or not clean.var_names.equals(ctrl.var_names):
        raise ValueError("Clean and sigma=0 cells/genes differ")
    batch = ctrl.obs["technical_batch"].astype(str).to_numpy()
    if not set(np.unique(batch)) == {"A", "B"}:
        raise ValueError("Batch values must be A and B")
    ct = labels(clean)
    if not np.array_equal(labels(ctrl), ct):
        raise ValueError("Cell types differ in sigma=0")
    print("Batch counts:", dict(zip(*np.unique(batch, return_counts=True))), flush=True)
    del ctrl

    clean_x = dense_x(clean)
    print("Fitting one scaler + PCA on CLEAN log1p expression (no extra normalization)", flush=True)
    scaler = StandardScaler()
    z_clean = scaler.fit_transform(clean_x).astype(np.float32)
    np.clip(z_clean, -10, 10, out=z_clean)
    pca = PCA(n_components=args.pcs, random_state=42, svd_solver="randomized")
    pca_clean = pca.fit_transform(z_clean).astype(np.float32)
    del z_clean

    rng = np.random.default_rng(20261028)
    sample = np.sort(rng.choice(clean.n_obs, size=min(args.plot_cells, clean.n_obs), replace=False))
    pd.DataFrame({"cell_id": clean.obs_names[sample]}).to_csv(OUT / "same_plot_cells.csv", index=False)
    print(f"Fitting a single reference UMAP on {len(sample)} clean cells", flush=True)
    mapper = UMAP(n_neighbors=15, min_dist=0.3, n_components=2,
                  random_state=42, transform_seed=42, n_jobs=1)
    ref_xy = mapper.fit_transform(pca_clean[sample]).astype(np.float32)
    is_a = batch[sample] == "A"
    projection = {"clean": ref_xy}
    pca_projection = {"clean": pca_clean[sample, :2]}
    per_celltype = []
    summary = []
    baseline_pca = pca_clean

    for key, filename in CONDITIONS:
        if filename is None:
            pca_now = baseline_pca
        else:
            print("Processing", key, flush=True)
            adata = sc.read_h5ad(DATA / filename)
            if not clean.obs_names.equals(adata.obs_names) or not clean.var_names.equals(adata.var_names):
                raise ValueError(f"Unmatched cell/gene order: {key}")
            if not np.array_equal(labels(adata), ct):
                raise ValueError(f"Cell-type labels changed: {key}")
            if "technical_batch" not in adata.obs or not np.array_equal(
                adata.obs["technical_batch"].astype(str).to_numpy(), batch
            ):
                raise ValueError(f"Batch assignment changed: {key}")
            x_now = dense_x(adata)
            if not np.array_equal(x_now[batch == "A"], clean_x[batch == "A"]):
                raise ValueError(f"Batch A expression not EXACTLY clean: {key}")
            z_now = scaler.transform(x_now).astype(np.float32)
            np.clip(z_now, -10, 10, out=z_now)
            pca_now = pca.transform(z_now).astype(np.float32)
            del x_now, z_now, adata
            # UMAP.transform maps into the SAME clean-coordinate system. This is
            # a projection, not a new UMAP fit (strong out-of-reference shifts
            # can be compressed, so PCA/mixing scores are necessary too).
            xy = mapper.transform(pca_now[sample]).astype(np.float32)
            xy[is_a] = ref_xy[is_a]  # A is unchanged; anchor its exact positions
            projection[key] = xy
            pca_projection[key] = pca_now[sample, :2].copy()

        mix = within_type_mixing(pca_now, batch, ct, k=args.knn)
        mix.insert(0, "condition", key)
        per_celltype.append(mix)
        weighted_cross = np.average(mix["observed_cross_batch_fraction"], weights=mix["n_cells"])
        weighted_expected = np.average(mix["random_mixing_expected_fraction"], weights=mix["n_cells"])
        b_shift = float(np.linalg.norm(pca_now[batch == "B"] - baseline_pca[batch == "B"], axis=1).mean())
        summary.append({
            "condition": key,
            "cross_batch_neighbor_fraction": weighted_cross,
            "random_mixing_expected_fraction": weighted_expected,
            "batch_mixing_ratio": weighted_cross / weighted_expected,
            "mean_B_pca_shift_from_clean": b_shift,
            "mean_within_type_ratio": float(mix["mixing_ratio"].mean()),
        })
        print(f"  {key:12} cross-batch kNN={weighted_cross:.3f}, "
              f"mixing ratio={weighted_cross / weighted_expected:.3f}, "
              f"mean B PCA shift={b_shift:.3f}", flush=True)

    pd.concat(per_celltype, ignore_index=True).to_csv(OUT / "batch_mixing_by_cell_type.csv", index=False)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT / "batch_mixing_summary.csv", index=False)

    save_panels(projection, ct[sample], batch[sample], OUT / "matched_reference_umap.png",
                "AMICI log-normal batch-effect sweep — same clean-reference UMAP",
                "Fixed CLEAN UMAP + projected distorted expression; same cells, scales, colors")
    save_panels(pca_projection, ct[sample], batch[sample], OUT / "matched_clean_pca.png",
                "AMICI log-normal batch-effect sweep — same CLEAN PCA coordinates",
                "Fixed CLEAN scaler and PCA; same cells, scales, colors")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    distorted = summary_df[summary_df.condition != "clean"].copy()
    distorted["sigma"] = [0, 0.5, 1, 1.5, 2]
    ax.plot(distorted.sigma, distorted.batch_mixing_ratio, marker="o", label="Distorted/Poisson control")
    ax.axhline(1, color="grey", linestyle="--", linewidth=1, label="Random mixing expectation")
    ax.axhline(summary_df.loc[summary_df.condition == "clean", "batch_mixing_ratio"].iloc[0],
               color="black", linestyle=":", linewidth=1.5, label="Untouched clean reference")
    ax.set(xlabel="Log-normal sigma (0 is Poisson-only resampling)",
           ylabel="Within-cell-type A/B mixing ratio",
           title=f"Batch mixing in shared clean PCA space (k={args.knn})")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "batch_mixing_vs_sigma.png", dpi=180)
    plt.close(fig)

    (OUT / "settings.json").write_text(json.dumps({
        "input_X": "original pre-normalized log1p expression (NO added normalization/log1p)",
        "scaler": "fit on clean, z-score each gene, clip to [-10,10]",
        "pca": f"PCA {args.pcs} components fit on clean only",
        "reference_umap": "fit on a fixed clean sample, use .transform on other conditions",
        "batch_assignment": "read sigma=0 control and verified identical across conditions",
        "cell_subsample_seed": 20261028, "plot_cell_count": len(sample),
        "within_type_knn": args.knn,
        "mixing_metric": "mean cross-batch neighbor fraction divided by random balanced expectation",
        "caveats": ["UMAP projection may compress out-of-reference distortions",
                    "kNN mixing is descriptive, not a significance test",
                    "A/B mixing should be assessed within cell type and in expression PCA space"],
    }, indent=2) + "\n")
    print("\nSaved corrected figures + metrics to", OUT, flush=True)
    print(summary_df.to_string(index=False, float_format=lambda a: f"{a:.3f}"), flush=True)


if __name__ == "__main__":
    main()
