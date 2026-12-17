#!/usr/bin/env python3
"""Breast cancer cross-dataset test of Carly's pinned dedicated AMICIBaseline.
Uses existing clean-reference DE/geometry scoring protocol; no change to installed AMICI.
"""
import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import pytorch_lightning as pl
import torch
from sklearn.metrics import average_precision_score
from amici import AMICI
from amici.callbacks import AttentionPenaltyMonitor
ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'experiments/carly_twoslice/vendor'
BENCH = ROOT / 'external/amici/benchmarks'
for directory in [BENCH, VENDOR]:
    if not directory.is_dir(): raise FileNotFoundError(directory)
    sys.path.insert(0,str(directory))
from amici_batch_baseline import AMICIBaseline
from amici_benchmark_utils import (get_amici_gene_task_scores,
    get_amici_neighbor_interaction_scores, get_amici_receiver_subtype_scores)
from benchmark_utils import get_receiver_gt_ranked_genes, get_interaction_gt_neighbor_classes

p=argparse.ArgumentParser()
p.add_argument('--dataset',required=True,choices=['clean','pc1','lognormal_sigma1','random_clean','random_shift','spatial_clean','spatial_shift'])
p.add_argument('--variant',required=True,choices=['original','baseline','mean_pre','baseline_sender'])
p.add_argument('--seed',type=int,default=42)
p.add_argument('--diagnostic-only',action='store_true')
p.add_argument('--smoke',action='store_true')
p.add_argument('--score-interactions',action='store_true')
a=p.parse_args()
CLEAN_PATH=ROOT/'data/raw/breast_cancer_42.h5ad'
PC1_PATH=ROOT/'results/carly_pc1_amici_trial/shift_2_seed_0/carly_pc1_full.h5ad'
LOG_PATH=ROOT/'data/processed/sigma_cuda_sweep/lognormal_sigma_1_seed4101.h5ad'
SPLITS_PATH=ROOT/'results/clean_baseline/manifests/splits.csv'
INTERACTIONS_PATH=ROOT/'results/clean_baseline/manifests/interactions.json'
input_path={'clean':CLEAN_PATH,'pc1':PC1_PATH,'lognormal_sigma1':LOG_PATH}.get(a.dataset, ROOT/'data/processed/final_validation'/f'{a.dataset}.h5ad')
existing=a.diagnostic_only
if existing and (a.smoke or a.variant not in ('original','baseline') or a.dataset not in ('clean','pc1','lognormal_sigma1')): raise ValueError('diagnostic-only is for completed original breast runs')
new_layout=a.dataset.startswith(('random_','spatial_'))
base_variant=a.variant in ('baseline','baseline_sender')
OUT=ROOT/'results'/('breast_final_validation_smoke' if a.smoke else 'breast_final_validation')/a.dataset/a.variant/f'seed_{a.seed}'
if not existing: OUT.mkdir(parents=True,exist_ok=True)

def dense(x): return x.toarray() if hasattr(x,'toarray') else np.asarray(x)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
clean=sc.read_h5ad(CLEAN_PATH)
ref=sc.read_h5ad(LOG_PATH,backed='r')
np.testing.assert_array_equal(clean.obs_names,ref.obs_names)
batch=ref.obs['technical_batch'].astype(str).to_numpy().copy()
ref.file.close()
assert set(batch)=={'A','B'}
full=clean.copy() if a.dataset=='clean' else sc.read_h5ad(input_path)
if new_layout: batch=full.obs['technical_batch'].astype(str).to_numpy().copy()
assert set(batch)=={'A','B'}
assert clean.shape==full.shape==(38845,500), (clean.shape,full.shape)
np.testing.assert_array_equal(clean.obs_names,full.obs_names)
np.testing.assert_array_equal(clean.var_names,full.var_names)
np.testing.assert_array_equal(clean.obsm['spatial'],full.obsm['spatial'])
for key in ['cell_type','subtype']:
    np.testing.assert_array_equal(clean.obs[key].astype(str),full.obs[key].astype(str))
if a.dataset!='clean':
    np.testing.assert_array_equal(batch,full.obs['technical_batch'].astype(str).to_numpy())
    np.testing.assert_array_equal(dense(clean.X[batch=='A']),dense(full.X[batch=='A']))
full.obs['technical_batch']=pd.Categorical(batch,categories=['A','B'])
sp=pd.read_csv(SPLITS_PATH)
np.testing.assert_array_equal(full.obs_names.astype(str),sp.cell_id.astype(str))
split=sp['split'].astype(str).to_numpy()
assert set(split)=={'train','validation','test'}
idx_test=np.flatnonzero(split=='test'); non_test=np.flatnonzero(split!='test')
# All correction statistics use the same outer training pool as the existing breast runs.
raw_observed=full.X.copy()
if a.variant in ('mean_pre','baseline_sender'):
    from final_sender_adapter import corrected_expression,install,LAYER
    xcorr=corrected_expression(full.X,full.obs.cell_type.astype(str).to_numpy(),batch,split!='test',kappa=10.)
    if a.variant=='mean_pre': full.X=xcorr
    else:
        full.layers[LAYER]=xcorr
        install()
fit=full[non_test].copy(); local=split[non_test]
train_idx=np.flatnonzero(local=='train'); val_idx=np.flatnonzero(local=='validation')
assert (len(train_idx),len(val_idx),len(idx_test))==(31851,3539,3455)
observed=raw_observed
cls=AMICIBaseline if base_variant else AMICI

def setup(data):
    kw=dict(labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
    if base_variant: kw['batch_key']='technical_batch'
    cls.setup_anndata(data,**kw)

config=dict(dataset=a.dataset,variant=a.variant,seed=a.seed,input_sha256=sha(input_path),
    clean_sha256=sha(CLEAN_PATH),splits_sha256=sha(SPLITS_PATH),interactions_sha256=sha(INTERACTIONS_PATH),
    baseline_source_sha256=sha(VENDOR/'amici_batch_baseline.py'),epochs=2 if a.smoke else 400,
    n_heads=10,n_neighbors=50,batch_size=256,lr=.001,patience=20,kappa=10.,
    value_l1=1e-5,attention_schedule=[1e-6,1e-5,15,30],profile_scope='outer_train_pool',
    gene_scope='full_tissue_clean_DE_reference',spatial_scope='held_out_receivers')
config['sender_mode']='pooled_mean_alignment' if a.variant=='baseline_sender' else 'raw'
config['preprocessing']='pooled_mean_alignment' if a.variant=='mean_pre' else 'none'
config['runner_sha256']=sha(Path(__file__))
if a.variant in ('mean_pre','baseline_sender'): config['adapter_sha256']=sha(Path(__file__).with_name('final_sender_adapter.py'))
if existing:
    OUT=ROOT/'results/breast_final_validation/diagnostics_existing'/a.dataset/a.variant/f'seed_{a.seed}'
    OUT.mkdir(parents=True,exist_ok=True)
cp=OUT/'config.json'
if cp.exists(): assert json.loads(cp.read_text())==config,'Existing run config mismatch'
else: cp.write_text(json.dumps(config,indent=2))
model_path=OUT/'model'
if existing:
    model_path=ROOT/'results/breast_carly_baseline'/a.dataset/a.variant/f'seed_{a.seed}'/'model'
    previous=json.loads((model_path.parent/'config.json').read_text())
    for k in previous:
        if k in config: assert previous[k]==config[k],k
    assert (model_path/'model.pt').exists(), model_path
    # Separate diagnostics directory; do not modify previous outputs.
    OUT=ROOT/'results/breast_final_validation/diagnostics_existing'/a.dataset/a.variant/f'seed_{a.seed}'
    OUT.mkdir(parents=True,exist_ok=True)
pl.seed_everything(a.seed);torch.set_num_threads(4)
if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
setup(fit)
if (model_path/'model.pt').exists():
    model=cls.load(str(model_path),adata=fit)
else:
    kw=dict(n_heads=10,value_l1_penalty_coef=1e-5)
    if base_variant: kw['kappa']=10.
    model=cls(fit,**kw)
    print('TRAIN',a.dataset,a.variant,a.seed,fit.shape,flush=True)
    model.train(max_epochs=config['epochs'],batch_size=256,
        external_indexing=[train_idx,val_idx,np.array([],dtype=int)],
        plan_kwargs={'lr':1e-3},early_stopping=True,
        early_stopping_monitor='elbo_validation',early_stopping_patience=20,
        check_val_every_n_epoch=1,accelerator='gpu',devices=1,use_wandb=False,
        callbacks=[AttentionPenaltyMonitor(start_val=1e-6,end_val=1e-5,
                    epoch_start=15,epoch_end=30,flavor='linear')])
    pd.concat(list(model.history.values()),axis=1).to_csv(OUT/'history.csv')
    model.save(str(model_path),overwrite=False)
# Verify saved profiles are not re-estimated on the evaluation tissue.
keys=['ct_profiles']+(['bt_profiles'] if base_variant else [])
expected={k:getattr(model.module,k).detach().cpu().clone() for k in keys}
del model,fit
setup(full)
model=cls.load(str(model_path),adata=full)
for k,v in expected.items(): torch.testing.assert_close(getattr(model.module,k).detach().cpu(),v)
model.to_device(torch.device('cuda:0'));model.module.eval()
pred=np.asarray(model.get_predictions(adata=full,indices=idx_test.tolist(),batch_size=128,prog_bar=False))
orig_x=dense(clean.X[idx_test]);obs_x=dense(observed[idx_test]);test_batch=batch[idx_test]
rows=[]
for b in ['A','B','all']:
    mask=test_batch==b if b!='all' else np.ones(len(idx_test),dtype=bool)
    rows.append(dict(dataset=a.dataset,train_seed=a.seed,batch=b,n_test=int(mask.sum()),
        MSE_to_clean=float(np.mean((pred[mask]-orig_x[mask])**2)),
        MSE_to_observed=float(np.mean((pred[mask]-obs_x[mask])**2)),
        MSE_to_model_target=float(np.mean((pred[mask]-dense(full.X[idx_test])[mask])**2))))
pd.DataFrame(rows).to_csv(OUT/'reconstruction.csv',index=False)
print(pd.DataFrame(rows).round(6).to_string(index=False))
if base_variant: model.technical_shift_table().to_csv(OUT/'empirical_batch_baseline_shifts.csv')

# Paired held-out vectors, for shift attribution; same cells/order across each pair.
resid=np.asarray(model.get_predictions(adata=full,indices=idx_test.tolist(),batch_size=128,get_residuals=True,prog_bar=False))
np.testing.assert_equal(resid.shape,pred.shape)
np.savez_compressed(OUT/'heldout_components.npz', cell_ids=full.obs_names[idx_test].astype(str).to_numpy(dtype=str),
    genes=full.var_names.astype(str).to_numpy(dtype=str), cell_type=full.obs.cell_type.iloc[idx_test].astype(str).to_numpy(dtype=str),
    batch=test_batch.astype(str), injected=(obs_x-orig_x), residual=resid, applied_baseline=pred-resid)
if existing:
    print('DIAGNOSTIC DONE',OUT,flush=True)
    sys.exit(0)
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
