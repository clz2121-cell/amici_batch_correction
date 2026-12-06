#!/usr/bin/env python3
"""Same-tissue stability benchmark using saved original AMICI models.
Same weights / new expression vs new weights / same expression. No training.
Head-aggregated scores avoid head-order matching. Test receivers only.
"""
from pathlib import Path
import argparse, itertools, json, sys
import numpy as np
import pandas as pd
import anndata as ad
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'external/amici/benchmarks'))
from amici import AMICI
from amici_benchmark_utils import get_amici_neighbor_interaction_scores, get_amici_gene_task_scores
from benchmark_utils import get_interaction_gt_neighbor_classes, get_receiver_gt_ranked_genes
from sender_adapter import corrected_expression, install, LAYER

p=argparse.ArgumentParser()
p.add_argument('--seeds',nargs='+',type=int,default=[21,42,99])
p.add_argument('--genes',action='store_true',help='Optional full-tissue gene ablation for all model/input pairs')
p.add_argument('--input',type=Path,default=ROOT/'results/carly_pc1_amici_trial/shift_2_seed_0/carly_pc1_full.h5ad')
p.add_argument('--tag',default='pc1')
p.add_argument('--clean-only',action='store_true',help='Only compare existing clean checkpoints')
a=p.parse_args()
assert a.tag.replace('_','').replace('-','').isalnum()
OUT=ROOT/'results/repro_frozen'/a.tag
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
clean=ad.read_h5ad(ROOT/'data/raw/breast_cancer_42.h5ad')
dist=ad.read_h5ad(a.input)
assert clean.shape==dist.shape
for v,w in [(clean.obs_names,dist.obs_names),(clean.var_names,dist.var_names),(clean.obsm['spatial'],dist.obsm['spatial'])]: np.testing.assert_array_equal(v,w)
for k in ['cell_type','subtype']: np.testing.assert_array_equal(clean.obs[k].astype(str),dist.obs[k].astype(str))
sp=pd.read_csv(ROOT/'results/clean_baseline/manifests/splits.csv')
np.testing.assert_array_equal(clean.obs_names.astype(str),sp.cell_id.astype(str))
tr=sp.split.eq('train').to_numpy(); test=np.flatnonzero(sp.split.eq('test').to_numpy())
batch=dist.obs.technical_batch.astype(str).to_numpy(); assert set(batch)=={'A','B'}
types=clean.obs.cell_type.astype(str).to_numpy()
ids=clean.obs_names.astype(str).to_numpy(); idpos=pd.Series(np.arange(len(ids)),index=ids)
xd=dist.X.toarray() if hasattr(dist.X,'toarray') else np.asarray(dist.X)
xc=clean.X.toarray() if hasattr(clean.X,'toarray') else np.asarray(clean.X)
np.testing.assert_array_equal(xc[batch=='A'],xd[batch=='A'])
corrected=dist.copy(); corrected.layers[LAYER]=corrected_expression(dist.X,types,batch,tr)
install()
rules=json.loads((ROOT/'results/clean_baseline/manifests/interactions.json').read_text())
for data in (clean,dist,corrected): AMICI.setup_anndata(data,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
for data in (dist,corrected): np.testing.assert_array_equal(clean.obsm['_nn_idx'],data.obsm['_nn_idx'])
truth=get_interaction_gt_neighbor_classes(clean,rules,'cell_type')
for col in ['cell_idx','neighbor_idx']: truth[col]=truth[col].astype(str)
truth=truth[truth.cell_idx.isin(ids[test])].copy().sort_values(['cell_idx','neighbor_idx']).reset_index(drop=True)
assert len(truth)==len(test)*50 and not truth.duplicated(['cell_idx','neighbor_idx']).any()
ri=idpos.loc[truth.cell_idx].to_numpy(); si=idpos.loc[truth.neighbor_idx].to_numpy()
y=truth['class'].to_numpy(int).reshape(-1,50)
receivers=ri.reshape(-1,50)[:,0]; assert np.all(ri.reshape(-1,50)==receivers[:,None])
recv_truth=clean.obs.subtype.astype(str).isin([r['interaction_subtype'] for r in rules.values()]).to_numpy(int)[receivers]
bs=batch[receivers]; sender_b=(batch[si]=='B').reshape(-1,50)
distance=-np.asarray(clean.obsm['_nn_dist'])[ri, np.argmax(np.asarray(clean.obsm['_nn_idx'])[ri]==si[:,None],axis=1)].reshape(-1,50)

def ap(labels,scores):
    labels=np.asarray(labels).ravel(); scores=np.asarray(scores).ravel()
    return float(average_precision_score(labels,scores)) if labels.sum() else np.nan

def rank_agreement(x,z):
    rx=rankdata(x,axis=1); rz=rankdata(z,axis=1)
    rx-=rx.mean(1,keepdims=True); rz-=rz.mean(1,keepdims=True)
    den=np.linalg.norm(rx,axis=1)*np.linalg.norm(rz,axis=1)
    rho=np.divide((rx*rz).sum(1),den,out=np.full(len(x),np.nan),where=den>0)
    # Stable tie-break: truth already sorted by neighbor id. Report ties at boundary.
    ox=np.argsort(-x,axis=1,kind='stable'); oz=np.argsort(-z,axis=1,kind='stable')
    ix=ox[:,:5]; iz=oz[:,:5]; inter=(ix[:,:,None]==iz[:,None,:]).any(axis=2).sum(axis=1)
    tie=(np.take_along_axis(x,ox[:,4:5],axis=1)==np.take_along_axis(x,ox[:,5:6],axis=1)).ravel() | (np.take_along_axis(z,oz[:,4:5],axis=1)==np.take_along_axis(z,oz[:,5:6],axis=1)).ravel()
    return rho, inter/(10-inter),tie

def model_path(train,seed):
    if train=='clean': return ROOT/f'results/scvi_latent_batch_induction/amici_results/clean_matched/train_seed_{seed}/model'
    return ROOT/f'results/carly_pc1_amici_trial/shift_2_seed_0/train_seed_{seed}/model'

rows=[]; agreement=[]; gene_rows=[]; predictions={}; profiles={}; scores={}
if a.genes:
    gt={k:get_receiver_gt_ranked_genes(clean,r['receiver'],r['interaction_subtype'],r['neutral_subtype'],'subtype')[['gene','class']] for k,r in rules.items()}
else: gt={}
conditions={'clean':clean} if a.clean_only else {'clean':clean,'distorted':dist,'mean_corrected':corrected}
train_conditions=['clean'] if a.clean_only or a.tag not in ('pc1','pc1_consensus') else ['clean','distorted']
if 'distorted' in train_conditions:
    assert a.input.resolve()==(ROOT/'results/carly_pc1_amici_trial/shift_2_seed_0/carly_pc1_full.h5ad').resolve(), 'Use a unique --tag for a non-PC1 input'

for train in train_conditions:
    for seed in a.seeds:
        path=model_path(train,seed); assert (path/'model.pt').exists(),path
        for inp,data in conditions.items():
            if train=='distorted' and inp=='mean_corrected': continue
            key=(train,seed,inp); print('EVAL',key,flush=True)
            model=AMICI.load(str(path),adata=data); model.module.eval()
            if inp=='mean_corrected':
                from amici._constants import NN_REGISTRY_KEYS
                from scvi import REGISTRY_KEYS
                ix=receivers[:8]; tensors=next(iter(model._make_data_loader(adata=data,indices=ix.tolist(),batch_size=len(ix))))
                np.testing.assert_allclose(tensors[NN_REGISTRY_KEYS.NN_X_KEY].detach().cpu().numpy(),data.layers[LAYER][data.obsm['_nn_idx'][ix]],atol=1e-6)
                np.testing.assert_allclose(tensors[REGISTRY_KEYS.X_KEY].detach().cpu().numpy(),xd[ix],atol=1e-6)
            profile=model.module.ct_profiles.detach().cpu().numpy().copy()
            if (train,seed) in profiles: np.testing.assert_array_equal(profile,profiles[(train,seed)])
            profiles[(train,seed)]=profile
            edge=get_amici_neighbor_interaction_scores(model,data)
            for c in ['cell_idx','neighbor_idx']: edge[c]=edge[c].astype(str)
            merged=truth[['cell_idx','neighbor_idx']].merge(edge[['cell_idx','neighbor_idx','amici_scores']],on=['cell_idx','neighbor_idx'],validate='one_to_one')
            assert len(merged)==len(truth)
            np.testing.assert_array_equal(merged[['cell_idx','neighbor_idx']].to_numpy(),truth[['cell_idx','neighbor_idx']].to_numpy())
            s=merged.amici_scores.to_numpy().reshape(-1,50); scores[key]=s
            with torch.no_grad(): pred=model.get_predictions(data,indices=receivers.tolist(),batch_size=128,prog_bar=False)
            predictions[key]=pred
            for b in ['all','A','B']:
                m=np.ones(len(bs),bool) if b=='all' else bs==b
                rows.append(dict(train=train,seed=seed,input=inp,receiver_batch=b,sender_AP=ap(y[m],s[m]),receiver_AP=ap(recv_truth[m],s[m].max(1)),distance_AP=ap(y[m],distance[m]),MSE_clean=float(np.mean((pred[m]-xc[receivers[m]])**2)),MSE_distorted=float(np.mean((pred[m]-xd[receivers[m]])**2)),sender_AP_A=ap(y[m][~sender_b[m]],s[m][~sender_b[m]]),sender_AP_B=ap(y[m][sender_b[m]],s[m][sender_b[m]])))
            for k,r in rules.items():
                if not a.genes: break
                g=get_amici_gene_task_scores(model,data,r['sender'],r['receiver'])
                g=gt[k].merge(g[g.sender==r['sender']][['gene','amici_scores']],on='gene',validate='one_to_one'); assert len(g)==clean.n_vars
                gene_rows.append(dict(train=train,seed=seed,input=inp,interaction=k,AP=ap(g['class'],g.amici_scores)))
            del model
            torch.cuda.empty_cache()

def compare(label,k1,k2):
    x,z=scores[k1],scores[k2]; rho,j,tie=rank_agreement(x,z)
    for b in ['all','A','B']:
        m=np.ones(len(bs),bool) if b=='all' else bs==b
        agreement.append(dict(comparison=label,first=str(k1),second=str(k2),receiver_batch=b,n=int(m.sum()),spearman=float(np.nanmean(rho[m])),valid_rho=int(np.isfinite(rho[m]).sum()),top5_jaccard=float(j[m].mean()),boundary_tie_rate=float(tie[m].mean()),prediction_MSE=float(np.mean((predictions[k1][m]-predictions[k2][m])**2))))
    return rho,j

for seed in a.seeds:
    if a.clean_only: continue
    k=('clean',seed,'clean'); d=('clean',seed,'distorted'); c=('clean',seed,'mean_corrected')
    rho,j=compare('frozen_input_shift',k,d)
    compare('frozen_mean_correction',k,c)
    # Dose of affected neighbors, conditional on receiver and existing graph.
    exposure=sender_b.mean(1); bins=pd.cut(exposure,[-.01,.25,.5,.75,1.],include_lowest=True)
    pd.DataFrame({'receiver':ids[receivers],'receiver_batch':bs,'fraction_B_neighbors':exposure,'spearman':rho,'top5_jaccard':j,'exposure_bin':bins.astype(str)}).to_csv(OUT/f'exposure_seed{seed}.csv',index=False)
    if 'distorted' in train_conditions:
        compare('matched_retraining_clean_input',k,('distorted',seed,'clean'))
        compare('matched_retraining_distorted_input',d,('distorted',seed,'distorted'))
        compare('matched_total_change',k,('distorted',seed,'distorted'))
for train in train_conditions:
    for inp in ['clean'] if a.clean_only else ['clean','distorted']:
        for s,t in itertools.combinations(a.seeds,2):
            compare(f'{train}_models_seed_noise_on_{inp}',(train,s,inp),(train,t,inp))

# Consensus ranks use a common pooled edge population, without ground-truth tuning.
# Receiver scores are aggregated separately after each model's max-neighbor readout.
consensus_rows=[]
for train in train_conditions:
    for inp in conditions:
        available=[seed for seed in a.seeds if (train,seed,inp) in scores]
        if not available: continue
        for k in range(1,len(available)+1):
            for seeds in itertools.combinations(available,k):
                matrices=[scores[(train,seed,inp)] for seed in seeds]
                edge_ranks=[rankdata(m.ravel(),method='average').reshape(m.shape)/m.size for m in matrices]
                rec_ranks=[rankdata(m.max(1),method='average')/len(m) for m in matrices]
                edge_mean=np.mean(edge_ranks,axis=0)
                rec_mean=np.mean(rec_ranks,axis=0)
                for b in ['all','A','B']:
                    mask=np.ones(len(bs),bool) if b=='all' else bs==b
                    consensus_rows.append(dict(train=train,input=inp,receiver_batch=b,
                        seeds=','.join(map(str,seeds)),n_models=k,
                        sender_AP=ap(y[mask],edge_mean[mask]),
                        receiver_AP=ap(recv_truth[mask],rec_mean[mask])))
consensus=pd.DataFrame(consensus_rows)
consensus.to_csv(OUT/'consensus_AP.csv',index=False)
print('\n=== CONSENSUS AP: pooled receivers, all combinations ===')
print(consensus[consensus.receiver_batch.eq('all')].round(4).to_string(index=False))

apdf=pd.DataFrame(rows); ag=pd.DataFrame(agreement)
apdf.to_csv(OUT/'frozen_metrics.csv',index=False); ag.to_csv(OUT/'attention_agreement.csv',index=False)
if gene_rows: pd.DataFrame(gene_rows).to_csv(OUT/'gene_AP.csv',index=False)
print('\n=== ABSOLUTE AP / MSE, pooled receivers ===')
print(apdf[apdf.receiver_batch=='all'].round(4).to_string(index=False))
print('\n=== ATTENTION AGREEMENT (descriptive, pairs not independent) ===')
if len(ag): print(ag[ag.receiver_batch=='all'].groupby('comparison')[['spearman','top5_jaccard','boundary_tie_rate','prediction_MSE']].agg(['mean','std','count']).round(4).to_string())
print('Output:',OUT)
