#!/usr/bin/env python3
"""Matched two-slice AMICI reproduction and factorial ablation.
Uses Carly's supplied data/GT and pinned model implementations. No breast-cancer paths.
"""
import argparse, json, os, sys, hashlib, importlib.metadata, itertools
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import torch
import pytorch_lightning as pl
from sklearn.metrics import average_precision_score
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent if HERE.parent.name=='experiments' else Path.cwd()
DATA=ROOT/'data/carly_twoslice'
RESULTS=ROOT/'results/carly_twoslice'
sys.path.insert(0,str(HERE/'vendor'))
from amici import AMICI
from amici.callbacks import AttentionPenaltyMonitor
from amici_batch_baseline import AMICIBaseline
from amici_batch import AMICIBatch
from amici_benchmark_utils import get_amici_gene_task_scores
from scvi import REGISTRY_KEYS
from amici._constants import NN_REGISTRY_KEYS

VARIANTS={'original':None,'baseline':None,'off':(False,False,False),
          'legacy_baseline':(True,False,False),'residual':(False,True,False),
          'neighbor':(False,False,True),'baseline_residual':(True,True,False),
          'baseline_neighbor':(True,False,True),'residual_neighbor':(False,True,True),
          'full':(True,True,True),'mean_pre':None,'affine_pre':None}
HP=dict(n_heads=8,n_neighbors=50,value_l1_penalty_coef=1e-5,lr=1e-3,
        batch_size=128,max_epochs=50,patience=20,start_val=1e-6,end_val=1e-3,
        epoch_start=10,epoch_end=40,flavor='linear',kappa=10.,min_group_count=8)
INTERACTIONS=json.loads((DATA/'3ct_twoslice_40_meta.json').read_text())['gt_interactions']

def dense(x): return x.toarray() if sp.issparse(x) else np.asarray(x)
def cats(a,k): return a.obs[k].astype(str).to_numpy()
def path_for(c):
    if c=='clean': return DATA/'3ct_twoslice_40.h5ad'
    if c=='induced': return DATA/'3ct_twoslice_40_induced.h5ad'
    if c.startswith('s') and c[1:].isdigit(): return DATA/'derived'/f'{c}.h5ad'
    raise ValueError(f'Unknown condition {c}')
def read(c):
    a=sc.read_h5ad(path_for(c))
    assert a.obs_names.is_unique and a.var_names.is_unique
    # Keep original expression values (including negatives); use same dtype/CSR as supplied.
    return a

def check_pair(a,b):
    assert a.shape==b.shape==(40000,500)
    assert a.obs_names.equals(b.obs_names) and a.var_names.equals(b.var_names)
    for k in ('batch','leiden','subtype','train_test_split'):
        assert np.array_equal(cats(a,k),cats(b,k)),k
    assert np.array_equal(np.asarray(a.obsm['spatial']),np.asarray(b.obsm['spatial']))
    A=cats(a,'batch')=='A'
    assert np.array_equal(dense(a.X[A]),dense(b.X[A])),'Batch A changed'
    assert set(cats(a,'train_test_split'))=={'train','test'}

def model_class(v):
    if v=='baseline': return AMICIBaseline
    if VARIANTS[v] is not None: return AMICIBatch
    return AMICI

def setup(cls,a):
    kw=dict(labels_key='leiden',coord_obsm_key='spatial',n_neighbors=HP['n_neighbors'])
    if cls is not AMICI: kw['batch_key']='batch'
    cls.setup_anndata(a,**kw)
    idx=np.asarray(a.obsm['_nn_idx']); b=cats(a,'batch')
    assert idx.shape==(a.n_obs,HP['n_neighbors'])
    assert not np.any(b[idx]!=b[:,None]), 'Cross-slice graph: old neighbor centering is invalid.'

def create(cls,a,v):
    kw=dict(n_heads=HP['n_heads'],value_l1_penalty_coef=HP['value_l1_penalty_coef'])
    if cls is AMICIBaseline: kw['kappa']=HP['kappa']
    if cls is AMICIBatch:
        b,r,n=VARIANTS[v]; kw.update(batch_baseline=b,center_residual=r,center_inputs=n,
                                    kappa=HP['kappa'],min_group_count=HP['min_group_count'])
    return cls(a,**kw)

def load_gt():
    g=pd.read_csv(DATA/'ground_truth_genes.csv',dtype={'gene':str,'interaction':str})
    e=pd.read_csv(DATA/'ground_truth_neighbor_interactions.csv',dtype={'cell_idx':str,'neighbor_idx':str})
    r=pd.read_csv(DATA/'ground_truth_receiver_subtypes.csv',dtype={'cell_idx':str})
    for d,keys in [(g,['gene','interaction']),(e,['cell_idx','neighbor_idx']),(r,['cell_idx'])]:
        assert not d.duplicated(keys).any(),keys
        assert set(d['class'].unique())<={0,1}, keys
    return g,e,r

def audit():
    a,b=read('clean'),read('induced');check_pair(a,b)
    print(pd.crosstab(a.obs['batch'],a.obs['train_test_split']))
    print(pd.crosstab(a.obs['batch'],a.obs['leiden']))
    print('expression ranges:',dense(a.X).min(),dense(a.X).max(),dense(b.X).min(),dense(b.X).max())
    d=dense(b.X)-dense(a.X)
    for t in sorted(set(cats(a,'leiden'))):
        z=d[(cats(a,'batch')=='B')&(cats(a,'leiden')==t)]
        print('type',t,'shift max within-type deviation',float(np.max(abs(z-z[0]))),'RMS',float(np.sqrt(np.mean(z*z))))
        assert np.max(abs(z-z[0]))<1e-5
    g,e,r=load_gt()
    assert len(g)==1000 and len(e)==2000000 and len(r)==40000
    assert set(g.gene)==set(a.var_names) and set(r.cell_idx)==set(a.obs_names)
    setup(AMICI,a)
    idx=np.asarray(a.obsm['_nn_idx']); names=a.obs_names.to_numpy()
    graph=pd.MultiIndex.from_arrays([np.repeat(names,idx.shape[1]),names[idx.ravel()]])
    truth=pd.MultiIndex.from_frame(e[['cell_idx','neighbor_idx']])
    assert graph.is_unique and graph.difference(truth).empty and truth.difference(graph).empty, 'GT graph differs from current AMICI version'
    # Verify geometric labels and receiver subtype truth, not only ID coverage.
    gt=e.set_index(['cell_idx','neighbor_idx']).loc[graph,'class'].to_numpy()
    dist=np.asarray(a.obsm['_nn_dist']); lab=cats(a,'leiden'); y=np.zeros(idx.shape,bool)
    for q in INTERACTIONS.values():
        y |= (lab[:,None]==q['receiver']) & (lab[idx]==q['sender']) & (dist<=q['length_scale'])
    assert np.array_equal(y.ravel(),gt.astype(bool)), 'Neighbor class mismatch'
    rr=r.set_index('cell_idx').loc[a.obs_names,'class'].to_numpy()
    assert np.array_equal(rr.astype(bool),np.isin(cats(a,'subtype'),[q['interaction_subtype'] for q in INTERACTIONS.values()]))
    for name,t in [('gene',g),('neighbor',e),('receiver',r)]: print(name,len(t),int(t['class'].sum()),float(t['class'].mean()))
    print('PASS: matched inputs, fixed GT, exact graph, no cross-slice neighbors')

def severity():
    a,b=read('clean'),read('induced');check_pair(a,b)
    x=dense(a.X).astype(np.float32); delta=dense(b.X).astype(np.float32)-x
    for t in sorted(set(cats(a,'leiden'))):
        z=delta[(cats(a,'batch')=='B')&(cats(a,'leiden')==t)]
        assert np.max(abs(z-z[0]))<1e-5,'Not an additive within-type shift'
    folder=DATA/'derived';folder.mkdir(exist_ok=True)
    for tag,alpha in [('s025',.25),('s050',.5),('s150',1.5),('s200',2.)]:
        out=folder/f'{tag}.h5ad'
        if out.exists(): print('EXISTS',out);continue
        z=a.copy();z.X=sp.csr_matrix(x+alpha*delta)
        z.uns['severity_note']=f'{alpha} times the exact supplied induced-minus-clean expression shift; count layer unchanged'
        z.write_h5ad(out,compression='gzip');print('SAVED',out)

def pre_params(a,v):
    # fit on outer training pool only, no clean paired targets and no GT used.
    x=dense(a.X);train=cats(a,'train_test_split')=='train';batch=cats(a,'batch');labels=cats(a,'leiden')
    params={}
    for t in sorted(set(labels)):
        aa=x[train&(batch=='A')&(labels==t)];bb=x[train&(batch=='B')&(labels==t)]
        assert len(aa)>10 and len(bb)>10
        ma,mb=aa.mean(0),bb.mean(0)
        scale=np.ones(a.n_vars,np.float32)
        if v=='affine_pre':
            sa,sb=aa.std(0),bb.std(0); good=(sa>1e-4)&(sb>1e-4)
            scale[good]=np.clip(sa[good]/sb[good],.25,4.)
            w=min(len(aa),len(bb))/(min(len(aa),len(bb))+HP['kappa']);scale=1+w*(scale-1)
        params[t]={'scale':scale.tolist(),'offset':(ma-scale*mb).tolist()}
    return params

def pre_apply(a,params):
    x=dense(a.X).astype(np.float32,copy=True); batch=cats(a,'batch');lab=cats(a,'leiden')
    for t,p in params.items():
        mask=(batch=='B')&(lab==t);x[mask]=x[mask]*np.asarray(p['scale'])+np.asarray(p['offset'])
    a.X=sp.csr_matrix(x)
    return a

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for z in iter(lambda:f.read(2**20),b''):h.update(z)
    return h.hexdigest()

def train_run(args):
    v,c,seed=args.variant,args.condition,args.seed
    folder=RESULTS/('smoke' if args.smoke else 'runs')/v/c/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    ck=folder/'model';cfg=folder/'config.json'; done=folder/'TRAIN_DONE'
    settings=dict(variant=v,condition=c,seed=seed,hyperparams=HP,epochs=2 if args.smoke else HP['max_epochs'],
                  source_hash=sha(path_for(c)),source_commits=['42f8ad09026fb36cc378612739ab3f5da3f1a30e','052e418384dbc592f345a9418a361b0b5b2d89f0','ea78c1854f8d7496b8da1a0e731accf6e0a3c21a'],
                  amici_version=importlib.metadata.version('amici-st'))
    if cfg.exists(): assert json.loads(cfg.read_text())==settings, f'Configuration mismatch: {folder}'
    else: cfg.write_text(json.dumps(settings,indent=2))
    if done.exists() and (ck/'model.pt').exists(): print('REUSE',ck);return folder
    if args.score_only: raise FileNotFoundError(f'No completed checkpoint: {ck}')
    a=read(c)
    if v in ('mean_pre','affine_pre'):
        pp=pre_params(a,v);(folder/'pre_params.json').write_text(json.dumps(pp));a=pre_apply(a,pp)
    fit=a[cats(a,'train_test_split')=='train'].copy()
    cls=model_class(v);pl.seed_everything(seed);setup(cls,fit); model=create(cls,fit,v)
    print('TRAIN',v,c,seed,fit.shape,flush=True)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable. Check nvidia-smi and the amici-gpu environment before training.')
    model.train(max_epochs=settings['epochs'],batch_size=HP['batch_size'],plan_kwargs={'lr':HP['lr']},
                early_stopping=True,early_stopping_monitor='elbo_validation',early_stopping_patience=HP['patience'],
                check_val_every_n_epoch=1,use_wandb=False,
                accelerator='gpu',devices=1,
                callbacks=[AttentionPenaltyMonitor(start_val=HP['start_val'],end_val=HP['end_val'],epoch_start=HP['epoch_start'],epoch_end=HP['epoch_end'],flavor=HP['flavor'])])
    model.save(str(ck),overwrite=True)
    pd.concat(list(model.history.values()),axis=1).to_csv(folder/'history.csv')
    if hasattr(model,'technical_shift_table'): model.technical_shift_table().to_csv(folder/'technical_shift.csv')
    done.write_text('ok\n');return folder

def ap_row(rows,task,scope,d):
    y=d['class'].to_numpy();s=pd.to_numeric(d['amici_scores']).to_numpy()
    if not np.isfinite(s).all(): raise ValueError(f'Nonfinite scores: {task} {scope}')
    rows.append(dict(task=task,scope=scope,AP=float(average_precision_score(y,s)) if np.any(y==1) else None,positives=int(y.sum()),n=len(y),prevalence=float(y.mean()) if len(y) else None))

def merge_exact(gt,scores,keys):
    assert not scores.duplicated(keys).any(),f'Duplicate scores {keys}'
    d=gt.merge(scores[keys+['amici_scores']],on=keys,how='left',validate='one_to_one')
    assert len(d)==len(gt)==len(scores) and d.amici_scores.notna().all(),f'GT/score coverage mismatch {keys}'
    return d

def asnum(z): return float(z.detach().cpu()) if torch.is_tensor(z) else float(z)

@torch.no_grad()
def edge_scores(model,a):
    # Exact vanilla attention definition used by the pinned official benchmark:
    # remove dummy neighbor, take maximum over heads, preserve cell-neighbor IDs.
    # Stream numeric arrays instead of building a 16-million-entry object dataframe.
    expected=np.asarray(a.obsm['_nn_idx']);n=a.n_obs;out=np.empty(expected.shape,np.float32)
    start=0
    for tensors in model._make_data_loader(adata=a,indices=list(range(n)),batch_size=128):
        ii=tensors[NN_REGISTRY_KEYS.NN_IDX_KEY].detach().cpu().numpy();end=start+len(ii)
        assert np.array_equal(ii,expected[start:end]),'Unexpected loader neighbor order'
        tensors={k:v.to(model.device) for k,v in tensors.items()}
        _,gen=model.module(tensors,generative_kwargs={'return_attention_patterns':True,'return_v':True},compute_loss=False)
        att=gen['attention_patterns'].detach().cpu().numpy()[:,:,:-1]
        assert att.shape==(len(ii),model.module.n_heads,model.n_neighbors),att.shape
        out[start:end]=att.max(axis=1);start=end
    assert start==n and np.isfinite(out).all()
    names=a.obs_names.to_numpy()
    return pd.DataFrame({'cell_idx':np.repeat(names,model.n_neighbors),'neighbor_idx':names[expected.ravel()],'amici_scores':out.ravel()})

@torch.no_grad()
def evaluate(args,folder):
    v,c,seed=args.variant,args.condition,args.seed; ec=args.eval_condition or c
    out=folder/f'eval_{ec}';out.mkdir(exist_ok=True)
    if (out/'EVAL_DONE').exists() and (out/'interaction_AP.csv').exists():print('REUSE',out);return
    a=read(ec);clean=read('clean');check_pair(clean,a)
    observed=dense(a.X).copy()
    if v in ('mean_pre','affine_pre'): a=pre_apply(a,json.loads((folder/'pre_params.json').read_text()))
    cls=model_class(v);pl.seed_everything(seed);setup(cls,a)
    model=cls.load(str(folder/'model'),adata=a)
    if torch.cuda.is_available(): model.to_device(torch.device('cuda:0'))
    model.module.eval()
    idx=np.flatnonzero(cats(a,'train_test_split')=='test'); batch=cats(a,'batch'); lab=cats(a,'leiden'); names=a.obs_names.to_numpy()
    pred=np.asarray(model.get_predictions(adata=a,indices=idx.tolist(),batch_size=128,prog_bar=False))
    recon=[]
    for s in ['all','A','B']:
        use=np.ones(len(idx),bool) if s=='all' else batch[idx]==s
        q=idx[use];p=pred[use]
        recon.append(dict(scope=s,n=len(q),MSE_model_target=float(np.mean((p-dense(a.X[q]))**2)),MSE_clean=float(np.mean((p-dense(clean.X[q]))**2)),MSE_raw_observed=float(np.mean((p-observed[q])**2)),test_reconstruction_loss=asnum(model.get_reconstruction_error(a,indices=q.tolist(),batch_size=128)['reconstruction_loss'])))
    pd.DataFrame(recon).to_csv(out/'reconstruction.csv',index=False)
    # Diagnostic: does the neighborhood residual carry the systematic technical shift?
    residual=np.asarray(model.get_predictions(adata=a,indices=idx.tolist(),batch_size=128,get_residuals=True,prog_bar=False))
    rv=[]
    for sl in ['A','B']:
        for ty in sorted(set(lab)):
            mask=(batch[idx]==sl)&(lab[idx]==ty)
            if mask.any():rv.append(dict(slice=sl,cell_type=ty,n_cells=int(mask.sum()),**dict(zip(a.var_names,residual[mask].mean(0)))))
    pd.DataFrame(rv).to_csv(out/'residual_group_vectors_test.csv',index=False)
    g,e,r=load_gt();rows=[];gs=[]
    for i,q in INTERACTIONS.items():
        s=get_amici_gene_task_scores(model,a,q['sender'],q['receiver']).copy()
        s=s[s.sender.astype(str)==q['sender']].copy();s['interaction']=i;gs.append(s)
    g=merge_exact(g,pd.concat(gs,ignore_index=True),['gene','interaction'])
    ap_row(rows,'gene','pooled',g)
    for i,d in g.groupby('interaction'):ap_row(rows,'gene',i,d)
    g.to_csv(out/'gene_scores.csv',index=False)
    # One official attention readout; receiver score is max over the exact same edges.
    es=edge_scores(model,a)
    es['amici_scores']=pd.to_numeric(es.amici_scores)
    e=merge_exact(e,es,['cell_idx','neighbor_idx']);del es
    bmap=pd.Series(batch,index=names);lmap=pd.Series(lab,index=names);tmap=pd.Series(cats(a,'train_test_split'),index=names)
    e['slice']=e.cell_idx.map(bmap);e['receiver_type']=e.cell_idx.map(lmap);e['sender_type']=e.neighbor_idx.map(lmap);e['is_test']=e.cell_idx.map(tmap).eq('test')
    assert e.slice.notna().all() and (e.slice==e.neighbor_idx.map(bmap)).all()
    rscore=e.groupby('cell_idx',sort=False)['amici_scores'].max().reset_index()
    r=merge_exact(r,rscore,['cell_idx']);r['slice']=r.cell_idx.map(bmap);r['receiver_type']=r.cell_idx.map(lmap);r['is_test']=r.cell_idx.map(tmap).eq('test')
    for task,df in [('neighbor',e),('receiver',r)]:
        for subset,block in [('all',df),('test',df[df.is_test])]:
            ap_row(rows,task,subset+'_pooled',block)
            for s,d in block.groupby('slice'):ap_row(rows,task,subset+'_slice_'+s,d)
            for i,q in INTERACTIONS.items():
                mask=block.receiver_type.eq(q['receiver'])
                if task=='neighbor':mask &= block.sender_type.eq(q['sender'])
                ap_row(rows,task,subset+'_'+i,block[mask])
                for s in ['A','B']:ap_row(rows,task,subset+'_'+i+'_slice_'+s,block[mask&block.slice.eq(s)])
    e[['cell_idx','neighbor_idx','class','amici_scores','is_test']].to_csv(out/'edge_scores.csv.gz',index=False,compression='gzip')
    r.to_csv(out/'receiver_scores.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'interaction_AP.csv',index=False)
    (out/'EVAL_DONE').write_text('ok\n')
    print(pd.DataFrame(rows).query("scope in ['pooled','all_pooled','test_pooled','all_slice_A','all_slice_B']").round(4).to_string(index=False));print('DONE',out,flush=True)

@torch.no_grad()
def equivalence():
    a=read('clean');a=a[cats(a,'train_test_split')=='train'].copy();b=a.copy()
    pl.seed_everything(22);setup(AMICI,a);m=create(AMICI,a,'original')
    pl.seed_everything(22);setup(AMICIBatch,b);n=create(AMICIBatch,b,'off')
    p1=dict(m.module.named_parameters());p2=dict(n.module.named_parameters())
    assert set(p1)==set(p2) and all(p1[k].shape==p2[k].shape for k in p1)
    for k in p1:p2[k].copy_(p1[k])
    m.module.eval();n.module.eval()
    t=next(iter(n._make_data_loader(adata=b,indices=list(range(32)),batch_size=32)))
    _,o=m.module(t,generative_kwargs={'return_attention_patterns':True},compute_loss=False)
    _,z=n.module(t,generative_kwargs={'return_attention_patterns':True},compute_loss=False)
    for k in ['prediction','residual','attention_patterns']:
        print(k,'max absolute diff',float((o[k]-z[k]).abs().max()))
        torch.testing.assert_close(o[k],z[k],atol=1e-5,rtol=1e-5)
    print('PASS: shared-weight forward equivalence on 32 clean training receivers (not proof of equal training dynamics)')

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','severity','equivalence','run']);p.add_argument('--variant',choices=list(VARIANTS),default='original');p.add_argument('--condition',default='clean');p.add_argument('--eval-condition');p.add_argument('--seed',type=int,default=22);p.add_argument('--smoke',action='store_true');p.add_argument('--score-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(2)
    if a.action=='audit':audit()
    elif a.action=='severity':severity()
    elif a.action=='equivalence':equivalence()
    else:
        folder=train_run(a);evaluate(a,folder)
if __name__=='__main__':main()
