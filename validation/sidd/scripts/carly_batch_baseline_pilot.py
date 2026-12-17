#!/usr/bin/env python3
"""Run Carly's AMICIBatch idea1 on the breast-cancer AMICI benchmark.

Requires clone of https://github.com/clz2121-cell/amici_batch_correction
into external/carly_batch_correction and the user's existing fixed benchmark splits.

This script does not modify the original data or Carly's source code.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import pytorch_lightning as pl
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
CARLY = ROOT / 'external/carly_batch_correction'
UPSTREAM_BENCH = ROOT / 'external/amici/benchmarks'
for directory in [CARLY, UPSTREAM_BENCH]:
    if not directory.exists():
        raise FileNotFoundError(f'Missing {directory}. See setup instructions.')
    sys.path.insert(0, str(directory))

from amici_batch import AMICIBatch
from amici.callbacks import AttentionPenaltyMonitor
from amici_benchmark_utils import (
    get_amici_gene_task_scores,
    get_amici_neighbor_interaction_scores,
    get_amici_receiver_subtype_scores,
)
from benchmark_utils import (
    get_receiver_gt_ranked_genes,
    get_interaction_gt_neighbor_classes,
)

p = argparse.ArgumentParser()
p.add_argument('--dataset', choices=['clean', 'pc1'], required=True)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--epochs', type=int, default=400)
p.add_argument('--score-interactions', action='store_true',
               help='Compute full-dataset ablation and attention AP (additional work).')
a = p.parse_args()

CLEAN_PATH = ROOT / 'data/raw/breast_cancer_42.h5ad'
PC1_PATH = ROOT / 'results/carly_pc1_amici_trial/shift_2_seed_0/carly_pc1_full.h5ad'
SPLITS_PATH = ROOT / 'results/clean_baseline/manifests/splits.csv'
INTERACTIONS_PATH = ROOT / 'results/clean_baseline/manifests/interactions.json'
OUT = ROOT / 'results/carly_batch_baseline_pilot' / a.dataset / f'seed_{a.seed}'
OUT.mkdir(parents=True, exist_ok=True)

clean = sc.read_h5ad(CLEAN_PATH)
pc1 = sc.read_h5ad(PC1_PATH)
np.testing.assert_array_equal(clean.obs_names, pc1.obs_names)
np.testing.assert_array_equal(clean.var_names, pc1.var_names)
np.testing.assert_array_equal(clean.obsm['spatial'], pc1.obsm['spatial'])
assert clean.shape == (38845, 500), clean.shape

if 'technical_batch' in pc1.obs:
    batch = pc1.obs['technical_batch'].astype(str).to_numpy()
else:
    refpath = ROOT / 'data/processed/sigma_cuda_sweep/lognormal_sigma_1_seed4101.h5ad'
    ref = sc.read_h5ad(refpath, backed='r')
    np.testing.assert_array_equal(clean.obs_names, ref.obs_names)
    batch = ref.obs['technical_batch'].astype(str).to_numpy().copy()
    ref.file.close()
assert set(batch) == {'A', 'B'}

full = clean if a.dataset == 'clean' else pc1
full.obs['technical_batch'] = pd.Categorical(batch, categories=['A','B'])

sp = pd.read_csv(SPLITS_PATH)
assert {'cell_id','split'} <= set(sp.columns), sp.columns.tolist()
np.testing.assert_array_equal(full.obs_names.astype(str), sp['cell_id'].astype(str))
split = sp['split'].astype(str).to_numpy()
assert set(split) == {'train','validation','test'}, set(split)
non_test = np.flatnonzero(split != 'test')
idx_test = np.flatnonzero(split == 'test')
fit = full[non_test].copy()
local = split[non_test]
train_idx = np.flatnonzero(local == 'train')
val_idx = np.flatnonzero(local == 'validation')
assert len(train_idx) == 31851 and len(val_idx) == 3539 and len(idx_test) == 3455

print('Condition:', a.dataset, 'seed:', a.seed, 'n_train:', len(train_idx),
      'n_validation:', len(val_idx), 'n_test:', len(idx_test), flush=True)
pl.seed_everything(a.seed)
torch.set_num_threads(4)
model_path = OUT / 'model'

# All three idea1 switches are exactly those in Carly's repository.
# Centering neighbor inputs is OFF because our batch A/B cells share one tissue.
AMICIBatch.setup_anndata(fit, batch_key='technical_batch',
                          labels_key='cell_type', coord_obsm_key='spatial', n_neighbors=50)
if (model_path / 'model.pt').exists():
    print('Reusing checkpoint:', model_path, flush=True)
    model = AMICIBatch.load(str(model_path), adata=fit)
else:
    model = AMICIBatch(fit,
        batch_baseline=True,
        center_residual=True,
        center_inputs=False,
        kappa=10.0,
        n_heads=10,
        attention_penalty_coef=1e-6,
        value_l1_penalty_coef=1e-5,
    )
    model.train(
        max_epochs=a.epochs,
        batch_size=256,
        external_indexing=[train_idx, val_idx, np.array([], dtype=int)],
        plan_kwargs={'lr': 1e-3},
        early_stopping=True,
        early_stopping_monitor='elbo_validation',
        early_stopping_patience=20,
        check_val_every_n_epoch=1,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        use_wandb=False,
        callbacks=[AttentionPenaltyMonitor(
            start_val=1e-6, end_val=1e-5,
            epoch_start=15, epoch_end=30, flavor='linear',
        )],
    )
    model.calibrate_residual_centering(fit)
    model.save(str(model_path), overwrite=False)
    print('Saved checkpoint:', model_path, flush=True)

# Evaluate the identical 3455 held-out cells for every condition.
AMICIBatch.setup_anndata(full, batch_key='technical_batch',
                          labels_key='cell_type', coord_obsm_key='spatial', n_neighbors=50)
model = AMICIBatch.load(str(model_path), adata=full)
model.module.eval()
pred = model.get_predictions(adata=full, indices=idx_test.tolist(), batch_size=128, prog_bar=False)
orig_x = clean.X[idx_test].toarray() if hasattr(clean.X, 'toarray') else np.asarray(clean.X[idx_test])
obs_x = full.X[idx_test].toarray() if hasattr(full.X, 'toarray') else np.asarray(full.X[idx_test])
test_batch = batch[idx_test]
rows = []
for b in ['A','B','all']:
    mask = test_batch == b if b != 'all' else np.ones(len(idx_test), dtype=bool)
    rows.append({
       'dataset': a.dataset, 'train_seed':a.seed, 'batch':b, 'n_test':int(mask.sum()),
       'MSE_to_clean': float(np.mean((pred[mask]-orig_x[mask])**2)),
       'MSE_to_observed': float(np.mean((pred[mask]-obs_x[mask])**2)),
    })
print('\n=== HELD-OUT RECONSTRUCTION ===')
print(pd.DataFrame(rows).round(6).to_string(index=False))
pd.DataFrame(rows).to_csv(OUT / 'reconstruction.csv', index=False)
model.technical_shift_table().to_csv(OUT / 'empirical_batch_baseline_shifts.csv')
print('Saved empirical batch baseline shifts', flush=True)

if a.score_interactions:
    interactions = json.loads(INTERACTIONS_PATH.read_text())
    ap_rows = []
    top_rows = []
    pooled_gt, pooled_score = [], []
    for name, rule in interactions.items():
        gt = get_receiver_gt_ranked_genes(clean, rule['receiver'],
             rule['interaction_subtype'], rule['neutral_subtype'], 'subtype')
        pred_df = get_amici_gene_task_scores(model, full, rule['sender'], rule['receiver'])
        pred_df = pred_df[pred_df['sender'] == rule['sender']]
        joined = gt[['gene','class']].merge(pred_df[['gene','amici_scores']],
                 on='gene', validate='one_to_one')
        y = joined['class'].to_numpy(dtype=int)
        score = joined['amici_scores'].to_numpy(dtype=float)
        ap = float(average_precision_score(y,score)) if y.sum() > 0 else np.nan
        ap_rows.append(dict(dataset=a.dataset, train_seed=a.seed,
            task='gene',scope=name,AP=ap,positives=int(y.sum()), n=len(y)))
        pooled_gt.extend(y.tolist())
        pooled_score.extend(score.tolist())
        joined.to_csv(OUT / f'gene_scores_{name}.csv', index=False)
        top = joined.nlargest(50, 'amici_scores')
        top_rows.append(dict(interaction=name, top50_true_positives=int(top['class'].sum())))
    ap_rows.append(dict(dataset=a.dataset,train_seed=a.seed,task='gene',scope='pooled',
        AP=float(average_precision_score(pooled_gt, pooled_score)),
        positives=int(np.sum(pooled_gt)),n=len(pooled_gt)))

    # Official AMICI attention scores; all possible spatial neighbors (no GITIII intersection).
    print('Computing sender and receiver scores...', flush=True)
    edge = get_amici_neighbor_interaction_scores(model, full)
    truth = get_interaction_gt_neighbor_classes(full, interactions, 'cell_type')
    test_ids = set(full.obs_names[idx_test].astype(str))
    edge['cell_idx'] = edge['cell_idx'].astype(str)
    edge['neighbor_idx'] = edge['neighbor_idx'].astype(str)
    truth['cell_idx'] = truth['cell_idx'].astype(str)
    truth['neighbor_idx'] = truth['neighbor_idx'].astype(str)
    j = edge[edge['cell_idx'].isin(test_ids)].merge(
        truth, on=['cell_idx','neighbor_idx'],validate='one_to_one')
    y = j['class'].to_numpy(dtype=int)
    ap_rows.append(dict(dataset=a.dataset,train_seed=a.seed,
       task='sender_geometric',scope='pooled',
       AP=float(average_precision_score(y,j['amici_scores'])),positives=int(y.sum()),n=len(y)))

    # Pooled receiver subtype AP across held-out receivers.
    recv = get_amici_receiver_subtype_scores(model, full)
    recv['cell_idx'] = recv['cell_idx'].astype(str)
    rec_mask = np.zeros(clean.n_obs, dtype=int)
    for rule in interactions.values():
        rec_mask |= (clean.obs['subtype'].astype(str).to_numpy() == rule['interaction_subtype'])
    target_map = dict(zip(clean.obs_names.astype(str), rec_mask))
    recv = recv[recv['cell_idx'].isin(test_ids)].drop_duplicates('cell_idx')
    recv['class'] = recv['cell_idx'].map(target_map).astype(int)
    ap_rows.append(dict(dataset=a.dataset,train_seed=a.seed,task='receiver_pooled_test',scope='pooled',
        AP=float(average_precision_score(recv['class'],recv['amici_scores'])),
        positives=int(recv['class'].sum()), n=len(recv)))
    ap_df = pd.DataFrame(ap_rows)
    ap_df.to_csv(OUT / 'interaction_AP.csv', index=False)
    pd.DataFrame(top_rows).to_csv(OUT / 'top50_counts.csv',index=False)
    print('\n=== INTERACTION AP ===')
    print(ap_df.round(4).to_string(index=False))
print('\nDONE:', OUT)
