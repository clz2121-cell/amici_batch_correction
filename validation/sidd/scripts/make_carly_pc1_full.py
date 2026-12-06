#!/usr/bin/env python3
"""Full-tissue Carly-style additive PC1 expression shift, exploratory only.

Matches the previous 6,000-cell visualization's PCA and RNG choices,
then applies its per-cell-type PC1 shifts to every Batch-B cell.
NOT a valid count simulator: result has synthetic log-expression X only.
"""
from pathlib import Path
import argparse
import json
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sigma_amici_sweep import dataset_path

p = argparse.ArgumentParser()
p.add_argument("--shift", type=float, default=2.0)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
assert args.shift > 0

clean = ad.read_h5ad(ROOT / "data/raw/breast_cancer_42.h5ad")
reference = ad.read_h5ad(dataset_path(1.0), backed="r")
try:
    np.testing.assert_array_equal(clean.obs_names, reference.obs_names)
    batch = reference.obs["technical_batch"].astype(str).to_numpy().copy()
finally:
    reference.file.close()
assert set(batch) == {"A", "B"}
labels = clean.obs["cell_type"].astype(str).to_numpy()
is_b = batch == "B"
rng = np.random.default_rng(args.seed)

# Reproduce the sample size, preprocessing and random choices from
# our Carly-style 6,000-cell demonstration, to make it comparable.
a = rng.choice(np.flatnonzero(~is_b), 3000, replace=False)
b = rng.choice(np.flatnonzero(is_b), 3000, replace=False)
idx = np.sort(np.r_[a, b])
Xsample = clean.X[idx].toarray().astype(np.float32)
tmp = ad.AnnData(X=Xsample)
sc.pp.scale(tmp, max_value=10)
sc.tl.pca(tmp, n_comps=30, svd_solver="arpack")
pc1 = np.asarray(tmp.obsm["X_pca"][:, 0], dtype=float)
v = np.asarray(tmp.varm["PCs"][:, 0], dtype=float)
gene_sd = np.asarray(tmp.var["std"], dtype=float)
assert np.isfinite(v).all() and np.isfinite(gene_sd).all()

# Apply the same cell-type-specific shifts to ALL Batch B cells.
X0 = clean.X.toarray().astype(np.float32)
X1 = X0.copy()
records = []
for ct in sorted(np.unique(labels)):
    sample_ct = labels[idx] == ct
    selected = is_b & (labels == ct)
    delta = (args.shift * pc1[sample_ct].std() *
             rng.uniform(0.5, 1.5) * rng.choice([-1, 1]))
    offset = (delta * v * gene_sd).astype(np.float32)
    pre = X1[selected] + offset
    clipped = float(np.mean(pre < 0))
    X1[selected] = np.maximum(pre, 0)
    records.append({"cell_type": ct, "shift": float(delta),
                    "n_changed_batch_B": int(selected.sum()),
                    "fraction_negative_preclip": clipped})

assert np.array_equal(X0[~is_b], X1[~is_b])
assert np.isfinite(X1).all() and np.min(X1) >= 0

# The expression-only shift does not have an invertible integer-count
# mechanism. Remove original count layer to prevent inconsistent claims.
result = clean.copy()
result.X = sparse.csr_matrix(X1)
if "counts" in result.layers:
    del result.layers["counts"]
result.raw = None
result.obs["technical_batch"] = pd.Categorical(batch)
result.uns["carly_pc1_expression_stress_test"] = json.dumps({
    "method": "additive PC1 shift in log-expression, clipped to zero",
    "shift": float(args.shift), "seed": int(args.seed),
    "PCA_fit": "6,000 balanced clean cells (exploratory fit)",
    "count_consistent": False, "batch_A_preserved": True,
    "trainable_X_only": True,
})
np.testing.assert_array_equal(result.obs_names, clean.obs_names)
np.testing.assert_array_equal(result.obsm["spatial"], clean.obsm["spatial"])

out = ROOT / "results/carly_pc1_amici_trial" / f"shift_{args.shift:g}_seed_{args.seed}"
out.mkdir(parents=True, exist_ok=True)
path = out / "carly_pc1_full.h5ad"
result.write_h5ad(path, compression="gzip")
pd.DataFrame(records).to_csv(out / "induction_by_celltype.csv", index=False)
old_zero = X0[is_b] == 0
new_zero = X1[is_b] == 0
print("Saved:", path, flush=True)
print("Cells / genes:", result.shape)
print("Changed Batch B expression fraction:", round(float(np.mean(X1[is_b] != X0[is_b])), 4))
print("Original zero -> positive fraction:", round(float(np.mean(old_zero & ~new_zero)), 4))
print("Positive -> zero fraction:", round(float(np.mean(~old_zero & new_zero)), 4))
print(pd.DataFrame(records).to_string(index=False))
print("CAUTION: expression-only stress test, not a sequencing-count simulation.")
