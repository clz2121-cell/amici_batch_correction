from pathlib import Path
import scanpy as sc
import matplotlib.pyplot as plt

BASE = Path("/home/siddharthareddy/research/amici-batch-effects")
OUT = BASE / "results" / "sigma_cuda_sweep" / "umaps"
OUT.mkdir(parents=True, exist_ok=True)

# clean/original
datasets = {
    "clean_original": BASE / "data" / "raw" / "breast_cancer_42.h5ad",
    "sigma_0": BASE / "data" / "processed" / "sigma_cuda_sweep" / "lognormal_sigma_0_seed4101.h5ad",
    "sigma_0p5": BASE / "data" / "processed" / "sigma_cuda_sweep" / "lognormal_sigma_0p5_seed4101.h5ad",
    "sigma_1": BASE / "data" / "processed" / "sigma_cuda_sweep" / "lognormal_sigma_1_seed4101.h5ad",
    "sigma_1p5": BASE / "data" / "processed" / "sigma_cuda_sweep" / "lognormal_sigma_1p5_seed4101.h5ad",
    "sigma_2": BASE / "data" / "processed" / "sigma_cuda_sweep" / "lognormal_sigma_2_seed4101.h5ad",
}

def find_cell_type_column(adata):
    candidates = [
        "cell_type",
        "celltype",
        "CellType",
        "annotation",
        "labels",
    ]
    for c in candidates:
        if c in adata.obs.columns:
            return c
    return None

def find_batch_column(adata):
    candidates = [
        "synthetic_batch",
        "batch",
        "technical_batch",
        "sim_batch",
    ]
    for c in candidates:
        if c in adata.obs.columns:
            return c
    return None

for name, path in datasets.items():
    print(f"\nProcessing {name}: {path}")
    adata = sc.read_h5ad(path)

    # Use expression matrix
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Since only 500 genes, we can use all genes directly
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, svd_solver="arpack")
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata, random_state=42)

    batch_col = find_batch_column(adata)
    celltype_col = find_cell_type_column(adata)

    if batch_col is not None:
        sc.pl.umap(
            adata,
            color=batch_col,
            show=False,
            frameon=False,
            title=f"{name} — batch",
            save=None,
        )
        plt.savefig(OUT / f"{name}_batch_umap.png", dpi=200, bbox_inches="tight")
        plt.close()

    if celltype_col is not None:
        sc.pl.umap(
            adata,
            color=celltype_col,
            show=False,
            frameon=False,
            title=f"{name} — cell type",
            save=None,
        )
        plt.savefig(OUT / f"{name}_celltype_umap.png", dpi=200, bbox_inches="tight")
        plt.close()

print(f"\nSaved all UMAPs to: {OUT}")