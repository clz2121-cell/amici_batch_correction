"""
Generate a clean TWO-SLICE semi-synthetic dataset for the AMICI batch-correction experiments.

Same recipe as the repo's benchmarks/generate_dataset.py (it imports those functions directly),
with one change: after clustering the PBMC data ONCE, it lays out two independent spatial slices
from the same clustered cells, so both slices share identical cell types and subtypes.

    slice A: x in [0, 2000],                 y in [0, 1000]
    slice B: x in [2000 + gap, 4000 + gap],  y in [0, 1000]   (gap keeps the slices from being neighbors)

Each slice gets the repo's train/test split (test = the strip 900 < x < 1100 within that slice),
and a `batch` column ("A" / "B"). No batch effect is added here; that is the next step.

Outputs (default names, inside --out-dir):
    3ct_twoslice_<seed>.h5ad      the two-slice dataset (same format as the repo's generated datasets)
    3ct_twoslice_<seed>_pp.h5ad   the clustered PBMC data both slices were sampled from (for reruns / checks)
    3ct_twoslice_<seed>_meta.json the settings and interactions used

Run from anywhere (it finds generate_dataset.py and benchmark_config.yaml in its own folder):
    python generate_two_slice.py --seed 40
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

HERE = Path(__file__).resolve().parent
BENCH = HERE  # data/3ct/ (holds generate_dataset.py, benchmark_config.yaml, gpu_utils.py)
sys.path.insert(0, str(BENCH))

import generate_dataset as gd  # noqa: E402  (the repo's generator; main() is not run on import)

# Same interactions as `3ct_dataset_2way` in benchmark_config.yaml (used if the YAML can't be read)
DEFAULT_GT_INTERACTIONS = {
    "interaction_1": {"sender": "0", "receiver": "2", "interaction_subtype": "2_sub1",
                      "neutral_subtype": "2_sub0", "length_scale": 10},
    "interaction_2": {"sender": "3", "receiver": "0", "interaction_subtype": "0_sub1",
                      "neutral_subtype": "0_sub0", "length_scale": 20},
}
CELL_TYPES = ("3", "0", "2")  # the three leiden clusters the repo's generator uses
RECT_LENGTH, RECT_WIDTH = 2000, 1000


def load_gt_interactions(config_path, dataset_key):
    """Read gt_interactions from the repo config so this stays in sync with it."""
    try:
        import yaml

        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        gt = cfg["datasets"][dataset_key]["gt_interactions"]
        print(f"Interactions read from {config_path} [{dataset_key}]")
        return gt
    except Exception as e:  # noqa: BLE001
        print(f"Could not read {config_path} ({e}); using built-in 3ct_dataset_2way interactions")
        return DEFAULT_GT_INTERACTIONS


def load_pbmc(pbmc_path):
    """Load the Fresh 68k PBMC data: given path, then the repo's /tmp cache, then ~/data, then download."""
    candidates = [pbmc_path, "/tmp/pbmc_ad.h5ad", os.path.expanduser("~/data/fresh_68k_pbmc_donor_a.h5ad")]
    for p in candidates:
        if p and os.path.exists(p):
            print(f"Loading PBMC data from {p}")
            return ad.read_h5ad(p)
    import scvi

    print("PBMC data not found locally; downloading with scvi.data.dataset_10x ...")
    pbmc = scvi.data.dataset_10x(dataset_name="fresh_68k_pbmc_donor_a")
    pbmc.write_h5ad("/tmp/pbmc_ad.h5ad")
    return pbmc


def preflight():
    """Fail in seconds, not after 15 min of scVI training, if a package the pipeline needs is missing."""
    needed = {
        "skmisc": "scikit-misc",   # highly_variable_genes(flavor="seurat_v3")
        "igraph": "igraph",        # sc.tl.leiden
        "leidenalg": "leidenalg",  # sc.tl.leiden
        "scvi": "scvi-tools",
        "torch": "torch",
        "amici": "amici-st",
        "yaml": "pyyaml",
    }
    missing = []
    for module, pip_name in needed.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(pip_name)
    if missing:
        sys.exit(f"Missing packages: {', '.join(missing)}\nInstall them with:  pip install {' '.join(missing)}")
    print("Preflight: all required packages found")


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.random.manual_seed(seed)
    except ImportError:
        pass
    try:
        import scvi

        scvi.settings.seed = seed
    except ImportError:
        pass


def cluster_pbmc(pbmc, interaction_df, max_tries):
    """The repo's preprocessing + subclustering + DEG check, retried until the check passes."""
    import scvi

    for attempt in range(1, max_tries + 1):
        print(f"\n--- Clustering attempt {attempt}/{max_tries} ---")
        adata_pp = gd._preprocess(pbmc, n_hvgs=500)
        missing = [ct for ct in CELL_TYPES if ct not in set(adata_pp.obs["leiden"].astype(str))]
        if missing:
            print(f"Leiden clusters {missing} missing after pruning small clusters; retrying with a new seed")
            scvi.settings.seed = np.random.randint(0, 1000)
            continue
        adata_pp = gd._subcluster(adata_pp, n_subcluster_per_cluster=3, n_genes_for_subclustering=50)
        adata_pp, ok = gd._check_positive_degs(adata_pp, interaction_df)
        if ok:
            return adata_pp
        print("Fewer than 10 positive DEGs for an interacting subtype; retrying with a new seed")
        scvi.settings.seed = np.random.randint(0, 1000)
    raise RuntimeError(f"Clustering did not pass the DEG check in {max_tries} attempts")


def make_slice(adata_pp, interaction_df, num_cells, name, x_offset):
    """One spatial slice from the repo's layout function, with its own train/test strip."""
    print(f"\nLaying out slice {name} ({num_cells} cells) ...")
    s = gd._generate_2d_triangular_gradient_data(
        adata_pp, *CELL_TYPES, interaction_df,
        num_cells=num_cells, rect_length=RECT_LENGTH, rect_width=RECT_WIDTH,
    )
    s = gd._create_train_test_split(s)  # uses this slice's own x (before the offset)

    coords = np.asarray(s.obsm["spatial"], dtype=float).copy()
    coords[:, 0] += x_offset
    s.obs_names = [f"{name}_{i}" for i in range(s.n_obs)]
    s.obsm["spatial"] = pd.DataFrame(coords, index=s.obs_names, columns=["X", "Y"])
    s.obs["batch"] = name
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=40, help="random seed (40 = first seed in the repo config)")
    p.add_argument("--cells-per-slice", type=int, default=20000, help="cells per slice (repo default 20000)")
    p.add_argument("--gap", type=float, default=1000.0, help="empty space between the slices along x")
    p.add_argument("--out-dir", default=str(BENCH / "generated"), help="where to write outputs (default data/3ct/generated)")
    p.add_argument("--name", default="3ct_twoslice", help="dataset name prefix")
    p.add_argument("--pbmc", default=None, help="path to the Fresh 68k PBMC .h5ad (optional)")
    p.add_argument("--config", default=str(BENCH / "benchmark_config.yaml"))
    p.add_argument("--config-dataset", default="3ct_dataset_2way", help="config entry to take interactions from")
    p.add_argument("--max-tries", type=int, default=10, help="max clustering retries")
    p.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}_{args.seed}.h5ad"
    pp_path = out_dir / f"{args.name}_{args.seed}_pp.h5ad"
    meta_path = out_dir / f"{args.name}_{args.seed}_meta.json"
    if out_path.exists() and not args.force:
        sys.exit(f"{out_path} already exists. Use --force to overwrite.")

    preflight()
    try:
        from gpu_utils import select_gpu

        select_gpu()
    except Exception:  # noqa: BLE001
        pass

    gt_interactions = load_gt_interactions(args.config, args.config_dataset)
    interaction_df = gd._create_interaction_df(gt_interactions)
    set_seeds(args.seed)

    # 1. Cluster the PBMC data once (shared by both slices)
    if pp_path.exists() and not args.force:
        print(f"Reusing clustered PBMC data from {pp_path}")
        adata_pp = ad.read_h5ad(pp_path)
    else:
        adata_pp = cluster_pbmc(load_pbmc(args.pbmc), interaction_df, args.max_tries).copy()
        adata_pp.write_h5ad(pp_path)
        print(f"Saved clustered PBMC data -> {pp_path}")

    # 2. Two layouts from the same clustered cells
    slice_a = make_slice(adata_pp, interaction_df, args.cells_per_slice, "A", x_offset=0.0)
    slice_b = make_slice(adata_pp, interaction_df, args.cells_per_slice, "B", x_offset=RECT_LENGTH + args.gap)

    # 3. Combine
    obsm_spatial = pd.concat([slice_a.obsm["spatial"], slice_b.obsm["spatial"]])
    for s in (slice_a, slice_b):
        del s.obsm["spatial"]
    adata = ad.concat([slice_a, slice_b], axis=0, merge="same")
    adata.obsm["spatial"] = obsm_spatial.loc[adata.obs_names]
    adata.obs["batch"] = pd.Categorical(adata.obs["batch"], categories=["A", "B"])
    for col in ("leiden", "subtype", "train_test_split"):
        adata.obs[col] = adata.obs[col].astype(str).astype("category")
    adata.uns["two_slice"] = {
        "seed": args.seed,
        "rect_length": RECT_LENGTH,
        "rect_width": RECT_WIDTH,
        "gap": args.gap,
        "slice_x_offsets": {"A": 0.0, "B": RECT_LENGTH + args.gap},
        "cell_types": list(CELL_TYPES),
    }
    adata.write_h5ad(out_path)

    meta = {
        "seed": args.seed,
        "cells_per_slice": args.cells_per_slice,
        "gap": args.gap,
        "slice_x_offsets": {"A": 0.0, "B": RECT_LENGTH + args.gap},
        "cell_types": list(CELL_TYPES),
        "gt_interactions": gt_interactions,
        "dataset": str(out_path),
        "clustered_pbmc": str(pp_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"\nWrote {out_path}")
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes; layers: {list(adata.layers)}")
    print(pd.crosstab(adata.obs["batch"], adata.obs["train_test_split"]))
    print(f"\nNext: python {HERE / 'check_two_slice.py'} {out_path}")


if __name__ == "__main__":
    main()