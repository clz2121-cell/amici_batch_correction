#!/usr/bin/env python3
"""Matched train-only-profile AMICI ablation; writes new outputs only."""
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
p.add_argument('--dataset', required=True, help='Unique condition tag (clean, pc1, or a count/lognormal tag)')
p.add_argument('--input', type=Path, help='Distorted h5ad; required for tags other than clean and pc1')
p.add_argument('--variant', required=True, choices=list(['off','baseline','residual','idea1','mean_preprocess','sender','joint']) + ['full_batch', 'full_no_residual'])
p.add_argument('--smoke', action='store_true', help='Separate 2-epoch test; never reuse as full result')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--epochs', type=int, default=400)
p.add_argument('--score-interactions', action='store_true',
               help='Compute full-dataset ablation and attention AP (additional work).')
a = p.parse_args()

CLEAN_PATH = ROOT / 'data/raw/breast_cancer_42.h5ad'
PC1_PATH = ROOT / 'results/carly_pc1_amici_trial/shift_2_seed_0/carly_pc1_full.h5ad'
SPLITS_PATH = ROOT / 'results/clean_baseline/manifests/splits.csv'
INTERACTIONS_PATH = ROOT / 'results/clean_baseline/manifests/interactions.json'
assert a.dataset.replace('_','').replace('-','').isalnum(), a.dataset
if a.dataset == 'clean':
    assert a.input is None, 'clean uses the original clean file'
    input_path = CLEAN_PATH
elif a.dataset == 'pc1' and a.input is None:
    input_path = PC1_PATH
else:
    assert a.input is not None, '--input is required'
    input_path = a.input.resolve()
OUT = ROOT / 'results' / ('repro_ablation_smoke' if a.smoke else 'repro_ablation') / a.dataset / a.variant / f'seed_{a.seed}'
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

full = clean.copy() if a.dataset == 'clean' else (pc1 if input_path == PC1_PATH else sc.read_h5ad(input_path))
np.testing.assert_array_equal(clean.obs_names, full.obs_names)
np.testing.assert_array_equal(clean.var_names, full.var_names)
np.testing.assert_array_equal(clean.obsm['spatial'], full.obsm['spatial'])
for key in ('cell_type','subtype'):
    np.testing.assert_array_equal(clean.obs[key].astype(str), full.obs[key].astype(str))
if a.dataset != 'clean':
    assert 'technical_batch' in full.obs
    np.testing.assert_array_equal(batch, full.obs['technical_batch'].astype(str).to_numpy())
    xa, xb = clean.X[batch=='A'], full.X[batch=='A']
    np.testing.assert_array_equal(xa.toarray() if hasattr(xa,'toarray') else xa, xb.toarray() if hasattr(xb,'toarray') else xb)
full.obs['technical_batch'] = pd.Categorical(batch, categories=['A','B'])
# Retain observed values before any mean preprocessing for reconstruction metrics.
observed = full.X.copy()

sp = pd.read_csv(SPLITS_PATH)
assert {'cell_id','split'} <= set(sp.columns), sp.columns.tolist()
np.testing.assert_array_equal(full.obs_names.astype(str), sp['cell_id'].astype(str))
split = sp['split'].astype(str).to_numpy()
assert set(split) == {'train','validation','test'}, set(split)
non_test = np.flatnonzero(split != 'test')
idx_test = np.flatnonzero(split == 'test')
# A minimal input-level comparator: subtract shrunk batch-by-type shifts from
# all cells, estimated on TRAIN ONLY. Keep the pooled type mean; no clipping.
if a.variant == 'mean_preprocess':
    x = full.X.toarray().astype(np.float32) if hasattr(full.X,'toarray') else np.asarray(full.X,dtype=np.float32).copy()
    types = full.obs['cell_type'].astype(str).to_numpy()
    for t in sorted(set(types)):
        m = (split=='train') & (types==t)
        assert m.any(), t
        mu = x[m].mean(0)
        for b in ['A','B']:
            group = m & (batch==b)
            n = int(group.sum())
            if n:
                delta = n/(n+10.0)*(x[group].mean(0)-mu)
                x[(types==t)&(batch==b)] -= delta
    full.X = x
if a.variant in ('sender','joint'):
    from sender_adapter import corrected_expression, install, LAYER
    install()
    full.layers[LAYER] = corrected_expression(full.X,
        full.obs['cell_type'].astype(str).to_numpy(), batch, split=='train')
fit = full[non_test].copy()
local = split[non_test]
train_idx = np.flatnonzero(local == 'train')
val_idx = np.flatnonzero(local == 'validation')
assert len(train_idx) == 31851 and len(val_idx) == 3539 and len(idx_test) == 3455

print('Condition:', a.dataset, 'variant:', a.variant, 'seed:', a.seed, 'n_train:', len(train_idx),
      'n_validation:', len(val_idx), 'n_test:', len(idx_test), flush=True)
pl.seed_everything(a.seed)
torch.set_num_threads(4)
model_path = OUT / 'model'

# Use the same class in all arms, so 'off' is the implementation control.
# Neighbor centering in Carly's source assumes a single batch per neighborhood.
# Do not enable it for mixed A/B neighborhoods.
from scvi import REGISTRY_KEYS
config = dict(dataset=a.dataset, variant=a.variant, input=str(input_path), seed=a.seed,
              epochs=2 if a.smoke else a.epochs, train_only_profiles=True,
              train_only_residual_calibration=True, n_heads=10, n_neighbors=50,
              sender_adapter=a.variant in ('sender','joint'), gene_scope='full_tissue_clean_DE_reference', spatial_scope='held_out_receivers',
              transductive_neighbor_context=True)
config_path=OUT/'config.json'
if config_path.exists():
    assert json.loads(config_path.read_text())==config, 'Existing output configuration differs; use another tag'
config_path.write_text(json.dumps(config,indent=2))
if not a.smoke and not torch.cuda.is_available():
    raise RuntimeError('CUDA not available')

def assign_train_profiles(model):
    manager=model.adata_manager
    X=manager.get_from_registry(REGISTRY_KEYS.X_KEY)
    labels=np.asarray(manager.get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel()
    batches=np.asarray(manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).ravel()
    training=np.zeros(len(labels),dtype=bool); training[train_idx]=True
    ct=np.zeros((model.module.n_labels,fit.n_vars),dtype=np.float32)
    bt=np.zeros((model.module.n_batch,model.module.n_labels,fit.n_vars),dtype=np.float32)
    counts=np.zeros((model.module.n_batch,model.module.n_labels),dtype=int)
    for t in range(model.module.n_labels):
        m=training & (labels==t)
        assert m.any(), f'No training observations for type {t}'
        ct[t]=np.asarray(X[m].mean(0)).ravel()
        for b in range(model.module.n_batch):
            g=m & (batches==b); n=int(g.sum()); counts[b,t]=n
            bt[b,t]=ct[t]+n/(n+10.)*(np.asarray(X[g].mean(0)).ravel()-ct[t]) if n else ct[t]
    with torch.no_grad():
        model.module.ct_profiles.copy_(torch.as_tensor(ct).reshape_as(model.module.ct_profiles))
        model.module.bt_profiles.copy_(torch.as_tensor(bt).reshape_as(model.module.bt_profiles))
    model.group_counts_=counts

def calibrate_train(model):
    if not model.module.center_residual: return
    model.module.eval()
    with torch.no_grad():
        model.module.resid_ema.zero_()
        r=model.get_predictions(adata=fit,indices=train_idx.tolist(),batch_size=128,get_residuals=True,prog_bar=False)
        labels=np.asarray(model.adata_manager.get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel()[train_idx]
        batches=np.asarray(model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).ravel()[train_idx]
        groups=batches*model.module.n_labels+labels
        for g in np.unique(groups):
            model.module.resid_ema[g].copy_(torch.as_tensor(r[groups==g].mean(0),device=model.module.resid_ema.device))

def verify_adapter(model, data, indices):
    from amici._constants import NN_REGISTRY_KEYS
    from sender_adapter import LAYER
    indices = np.asarray(indices,dtype=int)
    tensors = next(iter(model._make_data_loader(adata=data, indices=indices.tolist(), batch_size=len(indices))))
    nx = tensors[NN_REGISTRY_KEYS.NN_X_KEY].detach().cpu().numpy()
    expected = data.layers[LAYER][data.obsm['_nn_idx'][indices]]
    np.testing.assert_allclose(nx, expected, atol=1e-6)
    x = data.X[indices]
    x = x.toarray() if hasattr(x,'toarray') else np.asarray(x)
    np.testing.assert_allclose(tensors[REGISTRY_KEYS.X_KEY].detach().cpu().numpy(),x,atol=1e-6)
    print('Sender-only adapter verified: corrected neighbors, original receiver targets',flush=True)

AMICIBatch.setup_anndata(fit, batch_key='technical_batch',
                          labels_key='cell_type', coord_obsm_key='spatial', n_neighbors=50)
if (model_path / 'model.pt').exists():
    print('Reusing checkpoint:', model_path, flush=True)
    model = AMICIBatch.load(str(model_path), adata=fit)
else:
    model = AMICIBatch(fit,
        batch_baseline=a.variant in (
            'baseline','idea1','joint',
            'full_batch','full_no_residual'
        ),
        center_residual=a.variant in (
            'residual','idea1','full_batch'
        ),
        center_inputs=a.variant in (
            'full_batch','full_no_residual'
        ),
        kappa=10.0,
        n_heads=10,
        attention_penalty_coef=1e-6,
        value_l1_penalty_coef=1e-5,
    )
    assign_train_profiles(model)
    if a.variant in ('sender','joint'):
        verify_adapter(model, fit, train_idx[:8])
    model.train(
        max_epochs=2 if a.smoke else a.epochs,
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
    calibrate_train(model)
    pd.concat(list(model.history.values()),axis=1).to_csv(OUT/'history.csv')
    model.save(str(model_path), overwrite=False)
    print('Saved checkpoint:', model_path, flush=True)

# Evaluate the identical 3455 held-out cells for every condition.
AMICIBatch.setup_anndata(full, batch_key='technical_batch',
                          labels_key='cell_type', coord_obsm_key='spatial', n_neighbors=50)
expected={k:getattr(model.module,k).detach().cpu().clone() for k in ['ct_profiles','bt_profiles','resid_ema']}
model = AMICIBatch.load(str(model_path), adata=full)
for k,v in expected.items():
    torch.testing.assert_close(getattr(model.module,k).detach().cpu(),v)
model.module.eval()

if a.variant in ('full_batch','full_no_residual'):
    expected_switches = {
        'batch_baseline': True,
        'center_residual': a.variant == 'full_batch',
        'center_inputs': True,
    }

    actual_switches = {
        k: bool(getattr(model.module, k))
        for k in expected_switches
    }

    assert actual_switches == expected_switches, (
        actual_switches, expected_switches
    )

    (OUT / 'architecture_switches.json').write_text(
        json.dumps(actual_switches, indent=2)
    )

    print(
        "Architecture verified:",
        actual_switches,
        flush=True
    )

if a.variant in ('sender','joint'):
    verify_adapter(model, full, idx_test[:8])
pred = model.get_predictions(adata=full, indices=idx_test.tolist(), batch_size=128, prog_bar=False)
orig_x = clean.X[idx_test].toarray() if hasattr(clean.X, 'toarray') else np.asarray(clean.X[idx_test])
obs_x = observed[idx_test].toarray() if hasattr(observed,'toarray') else np.asarray(observed[idx_test])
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
        assert len(joined)==clean.n_vars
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
    assert len(j)==len(idx_test)*50
    ct_map=dict(zip(clean.obs_names.astype(str),clean.obs.cell_type.astype(str)))
    batch_map=dict(zip(clean.obs_names.astype(str),batch))
    j['receiver_type']=j.cell_idx.map(ct_map)
    j['receiver_batch']=j.cell_idx.map(batch_map)
    j['sender_batch']=j.neighbor_idx.map(batch_map)
    def score_table(task,scope,t):
        y=t['class'].to_numpy(dtype=int)
        ap_rows.append(dict(dataset=a.dataset,train_seed=a.seed,task=task,scope=scope,
            AP=float(average_precision_score(y,t['amici_scores'])) if y.sum() else np.nan,
            positives=int(y.sum()),n=len(y)))
    score_table('sender_geometric','pooled',j)
    for name,rule in interactions.items():
        score_table('sender_geometric',name,j[j.receiver_type==rule['receiver']])
    for b in ['A','B']:
        score_table('sender_by_receiver_batch',b,j[j.receiver_batch==b])
        score_table('sender_by_sender_batch',b,j[j.sender_batch==b])
    xy=np.asarray(clean.obsm['spatial'])
    pos=pd.Series(np.arange(clean.n_obs),index=clean.obs_names.astype(str))
    ri=j.cell_idx.map(pos).to_numpy(int); si=j.neighbor_idx.map(pos).to_numpy(int)
    j['distance']=np.linalg.norm(xy[ri]-xy[si],axis=1)
    j['distance_score']=-j['distance']
    score_table('sender_distance_only','pooled',j.assign(amici_scores=j.distance_score))
    j.to_csv(OUT/'heldout_edges.csv.gz',index=False)

    # Pooled receiver subtype AP across held-out receivers.
    recv = get_amici_receiver_subtype_scores(model, full)
    recv['cell_idx'] = recv['cell_idx'].astype(str)
    rec_mask = np.zeros(clean.n_obs, dtype=int)
    for rule in interactions.values():
        rec_mask |= (clean.obs['subtype'].astype(str).to_numpy() == rule['interaction_subtype'])
    target_map = dict(zip(clean.obs_names.astype(str), rec_mask))
    recv = recv[recv['cell_idx'].isin(test_ids)].drop_duplicates('cell_idx')
    recv['class'] = recv['cell_idx'].map(target_map).astype(int)
    assert len(recv)==len(idx_test)
    recv['receiver_batch']=recv.cell_idx.map(batch_map)
    recv['cell_type']=recv.cell_idx.map(ct_map)
    recv['subtype']=recv.cell_idx.map(dict(zip(clean.obs_names.astype(str),clean.obs.subtype.astype(str))))
    score_table('receiver_pooled_test','pooled',recv)
    for name,rule in interactions.items():
        subset=recv[(recv.cell_type==rule['receiver']) & recv.subtype.isin([rule['neutral_subtype'],rule['interaction_subtype']])].copy()
        subset['class']=(subset.subtype==rule['interaction_subtype']).astype(int)
        score_table('receiver_subtype',name,subset)
    for b in ['A','B']:
        score_table('receiver_by_batch',b,recv[recv.receiver_batch==b])
    recv.to_csv(OUT/'heldout_receivers.csv.gz',index=False)
    ap_df = pd.DataFrame(ap_rows)
    ap_df.to_csv(OUT / 'interaction_AP.csv', index=False)
    pd.DataFrame(top_rows).to_csv(OUT / 'top50_counts.csv',index=False)
    print('\n=== INTERACTION AP ===')
    print(ap_df.round(4).to_string(index=False))
print('\nDONE:', OUT)
