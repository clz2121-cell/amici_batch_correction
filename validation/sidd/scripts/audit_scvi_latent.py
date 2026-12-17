#!/usr/bin/env python3
"""Audit saved scVI latent-shift AMICI datasets before training."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from amici_batch_effects.simulation import count_layer, clean_targets, normalize_counts

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, default=42)
p.add_argument('--strengths', type=float, nargs='+', default=[0.5, 1.0])
a = p.parse_args()
clean = ad.read_h5ad(ROOT / 'data/raw/breast_cancer_42.h5ad')
orig = count_layer(clean)
targets = clean_targets(clean)
orig_totals = np.asarray(orig.sum(axis=1)).ravel()
rows=[]

for strength in a.strengths:
    tag = str(strength).replace('.', 'p')
    path = (ROOT / f'results/scvi_latent_batch_induction/seed_{a.seed}/datasets/'
            f'latent_z1_strength{tag}_seed{a.seed}.h5ad')
    if not path.is_file():
        raise FileNotFoundError(path)
    sim = ad.read_h5ad(path)
    new = count_layer(sim)
    b = sim.obs['technical_batch'].astype(str).to_numpy() == 'B'
    assert set(sim.obs['technical_batch'].astype(str)) == {'A','B'}
    np.testing.assert_array_equal(sim.obs_names, clean.obs_names)
    np.testing.assert_array_equal(sim.var_names, clean.var_names)
    np.testing.assert_array_equal(sim.obsm['spatial'], clean.obsm['spatial'])
    np.testing.assert_array_equal(sim.obs['train_test_split'], clean.obs['train_test_split'])
    assert (new[~b] != orig[~b]).nnz == 0, 'Batch A counts changed'
    assert (sim.X[~b] != clean.X[~b]).nnz == 0, 'Batch A expression changed'
    assert np.isfinite(new.data).all() and np.min(new.data,initial=0) >= 0
    assert np.isfinite(sim.X.data).all()
    np.testing.assert_array_equal(np.asarray(new.sum(axis=1)).ravel(), orig_totals)
    rebuilt = normalize_counts(new, targets)
    diff = (rebuilt - sim.X).tocsr()
    maxerr = float(np.max(np.abs(diff.data))) if diff.nnz else 0.
    assert maxerr < 2e-6, f'X is not the normalized counts: {maxerr}'
    empty = orig_totals == 0
    assert np.asarray(new[empty].sum(axis=1)).ravel().sum() == 0
    changed_nnz = (orig[b] != new[b]).nnz
    expression_delta = (sim.X[b] - clean.X[b]).tocsr()
    expr_mae = float(np.abs(expression_delta).sum() / (b.sum() * clean.n_vars))
    info = json.loads(sim.uns['scvi_latent_batch_json'])
    row = {
        'strength':strength,
        'batch_B_cells':int(b.sum()),
        'originally_empty_cells':int(empty.sum()),
        'changed_count_fraction_B':changed_nnz/(int(b.sum())*clean.n_vars),
        'mean_absolute_log_expression_change_B':expr_mae,
        'ratio_clip_rate_B':float(info['ratio_clip_rate_B']),
        'mean_decoder_curvature_B':float(info['mean_decoder_curvature_B']),
        'max_normalization_error':maxerr,
        'all_tests_passed':True,
    }
    rows.append(row)
    print(row,flush=True)

report = pd.DataFrame(rows)
report.to_csv(ROOT / f'results/scvi_latent_batch_induction/seed_{a.seed}/audit_summary.csv',index=False)
print('PASS: all datasets have valid nonnegative integer counts, unchanged Batch A, fixed geometry/splits, and matched X.')
