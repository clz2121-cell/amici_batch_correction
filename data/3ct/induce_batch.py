"""
Induce a technical batch effect in slice B of a clean two-slice dataset: a per-cell-type shift along PC1.

    python induce_batch.py ../data/3ct_twoslice_40.h5ad
    python induce_batch.py ../data/3ct_twoslice_40.h5ad --magnitude 2.0      # bigger shift
    python induce_batch.py ../data/3ct_twoslice_40.h5ad --mode uniform       # same shift for every type

What it does
  1. PCA on the clean X (log-normalized expression, what AMICI trains on); take the PC1 gene loadings v
     and the PC1 standard deviation sd.
  2. For every cell type t, pick a shift size along PC1:
        per-type (default): delta_t = sign_t * u_t * magnitude * sd,  sign_t = +-1, u_t ~ Uniform(0.5, 1.5)
        uniform:            delta_t = magnitude * sd for every type
  3. Add delta_t * v to X of every slice-B cell of type t. Slice A is untouched. Labels, positions,
     train/test split and layers['counts'] are untouched; only X changes.
  4. Check: re-project onto the same PC1 and confirm the B - A difference per type equals delta_t.

Because every slice-B cell of a type gets the same shift, the shift is purely technical: it carries
no information about neighbors, so any interaction AMICI attributes to it is spurious.

Outputs (next to the input, unless --out is given):
    <name>_induced.h5ad         the induced dataset (shift record in .uns['induced_batch'])
    <name>_induced_meta.json    settings, per-type shifts, and the interactions (read by check_two_slice.py)
    <name>_induced_shift.csv    per-type shift table: injected vs measured
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


def dense(M):
    return (M.toarray() if sparse.issparse(M) else np.asarray(M)).astype(np.float32)


def pc1_axis(X, seed):
    """PC1 gene loadings (unit vector), the gene means used for centering, and PC1's SD."""
    tmp = sc.AnnData(X.copy())
    sc.pp.pca(tmp, n_comps=10, random_state=seed)
    v = tmp.varm["PCs"][:, 0].astype(np.float32)
    v /= np.linalg.norm(v)
    mean = X.mean(0)
    pc1 = (X - mean) @ v
    return v, mean, float(pc1.std())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", help="clean two-slice .h5ad from generate_two_slice.py")
    p.add_argument("--magnitude", type=float, default=1.0, help="shift size in PC1 standard deviations (default 1.0)")
    p.add_argument("--mode", choices=["per-type", "uniform"], default="per-type")
    p.add_argument("--shift-batch", default="B", help="which slice gets the shift (default B)")
    p.add_argument("--seed", type=int, default=0, help="seed for the per-type shift draws")
    p.add_argument("--out", default=None, help="output .h5ad (default <name>_induced.h5ad next to the input)")
    args = p.parse_args()

    src = Path(args.dataset)
    out = Path(args.out) if args.out else src.with_name(src.stem + "_induced.h5ad")
    adata = sc.read_h5ad(src)
    for c in ("batch", "leiden"):
        adata.obs[c] = adata.obs[c].astype(str).astype("category")
    X = dense(adata.X)
    if X.max() > 50 or np.isclose(X[X > 0][:100000], np.round(X[X > 0][:100000])).mean() > 0.9:
        raise SystemExit("STOP: X looks like raw counts, not log-normalized expression; an additive shift assumes log scale.")

    batch = adata.obs["batch"].astype(str).values
    ctype = adata.obs["leiden"].astype(str).values
    if args.shift_batch not in set(batch):
        raise SystemExit(f"batch '{args.shift_batch}' not found; batches are {sorted(set(batch))}")
    ref_batches = sorted(set(batch) - {args.shift_batch})

    # 1. PC1 axis from the clean data
    v, mean, sd = pc1_axis(X, args.seed)
    print(f"{src.name}: {adata.n_obs} cells x {adata.n_vars} genes; PC1 SD = {sd:.3f}")

    # 2. Per-type shift sizes
    rng = np.random.default_rng(args.seed)
    types = sorted(set(ctype))
    shifts = {}
    for t in types:
        if args.mode == "uniform":
            shifts[t] = args.magnitude * sd
        else:
            shifts[t] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5) * args.magnitude * sd)

    # 3. Apply to the shifted slice only
    pc1_before = (X - mean) @ v
    X_ind = X.copy()
    for t in types:
        m = (batch == args.shift_batch) & (ctype == t)
        X_ind[m] += shifts[t] * v
    pc1_after = (X_ind - mean) @ v

    # 4. Verify: B - A per type, before vs after, against what was injected
    rows = []
    for t in types:
        mb = (batch == args.shift_batch) & (ctype == t)
        ma = np.isin(batch, ref_batches) & (ctype == t)
        before = pc1_before[mb].mean() - pc1_before[ma].mean()
        after = pc1_after[mb].mean() - pc1_after[ma].mean()
        rows.append({"cell_type": t, "n_cells_shifted": int(mb.sum()), "injected_shift": shifts[t],
                     "injected_in_SDs": shifts[t] / sd, "B_minus_A_before": before,
                     "B_minus_A_after": after, "measured_shift": after - before})
    table = pd.DataFrame(rows)
    print("\nPC1 shift per cell type (slice B minus slice A, in PC1 units)")
    print(table.round(3).to_string(index=False))
    err = (table["measured_shift"] - table["injected_shift"]).abs().max()
    print(f"\nmax |measured - injected| = {err:.2e}  ({'OK' if err < 1e-3 * max(sd, 1) else 'CHECK THIS'})")
    neg = float((X_ind < 0).mean())
    print(f"fraction of X entries below 0 after the shift: {neg:.3%}"
          + ("  (expected for a negative shift on log-scale data; AMICI trains on X as-is)" if neg > 0 else ""))

    # Save
    adata.X = sparse.csr_matrix(X_ind) if sparse.issparse(adata.X) else X_ind
    adata.uns["induced_batch"] = {
        "source": str(src), "mode": args.mode, "magnitude_sd": args.magnitude, "pc1_sd": sd,
        "shift_batch": args.shift_batch, "seed": args.seed,
        "shift_per_type": {t: float(s) for t, s in shifts.items()},
    }
    adata.varm["induced_pc1_loading"] = v.reshape(-1, 1)
    adata.write_h5ad(out)

    meta = dict(adata.uns["induced_batch"])
    src_meta = src.with_name(src.stem + "_meta.json")
    if src_meta.exists():
        meta["gt_interactions"] = json.loads(src_meta.read_text())["gt_interactions"]
    meta["dataset"] = str(out)
    out.with_name(out.stem + "_meta.json").write_text(json.dumps(meta, indent=2))
    table.to_csv(out.with_name(out.stem + "_shift.csv"), index=False)

    print(f"\nWrote {out}")
    print("Next:")
    print(f"  python check_two_slice.py {out}        # labels should all still PASS; section 6 should now show the shift")
    print(f"  python umap_batches.py {src} {out}     # clean vs induced, side by side")


if __name__ == "__main__":
    main()
