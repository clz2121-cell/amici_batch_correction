#!/usr/bin/env python3
"""Paired real MERFISH pilot; reuse pinned AMICI and Carly's three-switch class."""
import argparse, hashlib, inspect, json, os, subprocess, sys, shutil
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
import torch
import pytorch_lightning as pl
from lightning.pytorch.callbacks import Callback
from scvi import REGISTRY_KEYS
import amici
from amici import AMICI
from amici._constants import NN_REGISTRY_KEYS as NN
from amici.callbacks import AttentionPenaltyMonitor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
VENDOR=HERE.parent/'carly_twoslice'/'vendor'
sys.path.insert(0,str(VENDOR))
from amici_batch import AMICIBatch

HP=dict(n_heads=8,n_neighbors=50,value_l1_penalty_coef=1e-5,lr=1e-3,
        batch_size=128,max_epochs=50,patience=20,start_val=1e-6,end_val=1e-3,
        epoch_start=10,epoch_end=40,flavor='linear',kappa=10.,min_group_count=8)

def dense(x): return x.toarray() if sparse.issparse(x) else np.asarray(x)
def vals(a,key): return a.obs[key].astype(str).to_numpy()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def graph(a,k):
    """Every receiver sees only different-type optimization-train senders on its own slice."""
    xy=np.asarray(a.obsm['spatial'],dtype=np.float64)
    sl,ty,sp=map(lambda z: vals(a,z),['slice','cell_type','split'])
    ix=np.full((a.n_obs,k),-1,dtype=np.int64); dist=np.full(ix.shape,np.nan,dtype=np.float32)
    for s in np.unique(sl):
        for t in np.unique(ty[sl==s]):
            r=np.flatnonzero((sl==s)&(ty==t))
            q=np.flatnonzero((sl==s)&(ty!=t)&(sp=='train'))
            if len(q)<k: raise ValueError(f'{s}/{t}: only {len(q)} eligible senders, need {k}')
            dd,j=NearestNeighbors(n_neighbors=k,metric='euclidean').fit(xy[q]).kneighbors(xy[r])
            ix[r]=q[j]; dist[r]=dd
    assert (ix>=0).all() and np.isfinite(dist).all()
    assert (sl[ix]==sl[:,None]).all() and (ty[ix]!=ty[:,None]).all()
    assert (sp[ix]=='train').all() and (ix!=np.arange(len(ix))[:,None]).all()
    assert (np.diff(np.sort(ix,axis=1),axis=1)>0).all()
    return ix,dist

def attach_graph(a,master,ix,dist):
    # Reindex one master graph exactly, rather than independently breaking distance ties.
    rows=master.obs_names.get_indexer(a.obs_names)
    assert (rows>=0).all()
    inverse=np.full(master.n_obs,-1,dtype=np.int64); inverse[rows]=np.arange(len(rows))
    local=inverse[ix[rows]]
    assert (local>=0).all(), 'Missing train sender in subset'
    a.obsm['_nn_idx']=local; a.obsm['_nn_dist']=dist[rows].copy()
    a.uns[NN.NUM_NEIGHBORS_KEY]=HP['n_neighbors']

def setup_fit(cls,a):
    # The upstream setup normally rebuilds a global graph. Temporarily substitute
    # a checked precomputed graph for THIS registration only. Restore immediately.
    prior=cls.__dict__.get('_compute_nn'); owned='_compute_nn' in cls.__dict__
    def precomputed(adata,coord_obsm_key,index_key,dist_key,n_neighbors,**kw):
        assert adata is a and n_neighbors==HP['n_neighbors']
        assert coord_obsm_key=='spatial' and index_key=='_nn_idx' and dist_key=='_nn_dist'
        assert kw.get('exclude_self_labels') is True
        assert adata.obsm[index_key].shape==(adata.n_obs,n_neighbors)
    cls._compute_nn=staticmethod(precomputed)
    try:
        kw=dict(labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=HP['n_neighbors'])
        if cls is AMICIBatch: kw['batch_key']='batch'
        cls.setup_anndata(a,**kw)
    finally:
        if owned: setattr(cls,'_compute_nn',prior)
        else: delattr(cls,'_compute_nn')

def audit_loader(model,a,rows):
    """Check all actual loader IDs, distances, expression tensors and category labels."""
    assert len(rows)>0
    labels=np.asarray(model.get_from_registry(a,REGISTRY_KEYS.LABELS_KEY)).reshape(-1)
    batches=vals(a,'slice'); types=vals(a,'cell_type'); split=vals(a,'split')
    x=dense(a.X); offset=0
    for t in model._make_data_loader(adata=a,indices=rows.tolist(),batch_size=128,shuffle=False):
        nn=t[NN.NN_IDX_KEY].cpu().numpy(); rr=rows[offset:offset+len(nn)]; offset+=len(nn)
        np.testing.assert_array_equal(nn,a.obsm['_nn_idx'][rr])
        np.testing.assert_allclose(t[NN.NN_DIST_KEY].cpu().numpy(),a.obsm['_nn_dist'][rr],rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(t[REGISTRY_KEYS.X_KEY].cpu().numpy(),x[rr])
        np.testing.assert_array_equal(t[NN.NN_X_KEY].cpu().numpy(),x[nn])
        np.testing.assert_array_equal(t[REGISTRY_KEYS.LABELS_KEY].cpu().numpy().reshape(-1),labels[rr])
        np.testing.assert_array_equal(t[NN.NN_LABELS_KEY].cpu().numpy().reshape(nn.shape),labels[nn])
        assert (batches[nn]==batches[rr,None]).all() and (types[nn]!=types[rr,None]).all()
        assert (split[nn]=='train').all() and (nn!=rr[:,None]).all()
        if isinstance(model,AMICIBatch):
            bat=np.asarray(model.get_from_registry(a,REGISTRY_KEYS.BATCH_KEY)).reshape(-1)
            np.testing.assert_array_equal(t[REGISTRY_KEYS.BATCH_KEY].cpu().numpy().reshape(-1),bat[rr])
    assert offset==len(rows)
    print(f'PASS actual loader: {len(rows)} receivers, {len(rows)*HP["n_neighbors"]} edges',flush=True)

class BestValidation(Callback):
    """Restore best non-sanity validation ELBO (not terminal weights)."""
    def __init__(self,train,val):
        super().__init__(); self.train=train; self.val=val; self.best=float('inf'); self.state=None; self.epoch=None; self.rows=[]
    def on_fit_start(self,trainer,pl_module):
        dm=trainer.datamodule
        np.testing.assert_array_equal(np.sort(dm.train_idx),np.sort(self.train))
        np.testing.assert_array_equal(np.sort(dm.val_idx),np.sort(self.val))
        assert len(dm.test_idx)==0
    def on_train_epoch_end(self,trainer,pl_module):
        for key,val in trainer.callback_metrics.items():
            if ('train' in key or 'loss' in key) and torch.is_tensor(val):
                assert torch.isfinite(val).all(),f'Nonfinite metric {key}'
    def on_validation_end(self,trainer,pl_module):
        if trainer.sanity_checking: return
        m=trainer.callback_metrics
        if 'elbo_validation' not in m: raise RuntimeError(f'No elbo_validation: {list(m)}')
        v=float(m['elbo_validation'].detach().cpu()); assert np.isfinite(v),'Nonfinite validation ELBO'
        self.rows.append({'epoch':int(trainer.current_epoch),'elbo_validation':v})
        if v<self.best:
            self.best=v; self.epoch=int(trainer.current_epoch)
            self.state={k:t.detach().cpu().clone() for k,t in pl_module.module.state_dict().items()}
        print(f'validation epoch={trainer.current_epoch} ELBO={v:.6f} best={self.best:.6f}',flush=True)

@torch.no_grad()
def readout(model,a,rows):
    model.module.eval(); pred=[]; res=[]; heads=[]; dummy=[]; offset=0
    for t in model._make_data_loader(adata=a,indices=rows.tolist(),batch_size=128,shuffle=False):
        nn=t[NN.NN_IDX_KEY].cpu().numpy(); rr=rows[offset:offset+len(nn)]; offset+=len(nn)
        np.testing.assert_array_equal(nn,a.obsm['_nn_idx'][rr])
        t={k:v.to(model.device) for k,v in t.items()}
        _,g=model.module(t,generative_kwargs={'return_attention_patterns':True},compute_loss=False)
        p=g['prediction'].detach().cpu().numpy(); r=g['residual'].detach().cpu().numpy()
        w=g['attention_patterns'].detach().cpu().numpy()
        assert p.shape==r.shape==(len(nn),a.n_vars) and w.shape==(len(nn),HP['n_heads'],HP['n_neighbors']+1)
        assert np.isfinite(p).all() and np.isfinite(r).all() and np.isfinite(w).all() and (w>=0).all()
        np.testing.assert_allclose(w.sum(axis=-1),1,atol=2e-5)
        pred.append(p);res.append(r);heads.append(w[:,:,:-1]);dummy.append(w[:,:,-1])
    assert offset==len(rows)
    return tuple(np.concatenate(z,axis=0) for z in [pred,res,heads,dummy])

def baseline_vectors(a,rows,train):
    x=dense(a.X); t=vals(a,'cell_type'); s=vals(a,'slice')
    global_mean={q:x[train[t[train]==q]].mean(0) for q in np.unique(t)}
    group={}
    for z in np.unique(s):
        for q in global_mean:
            ii=train[(s[train]==z)&(t[train]==q)]
            mu=global_mean[q]
            group[z,q]=mu+len(ii)/(len(ii)+HP['kappa'])*(x[ii].mean(0)-mu) if len(ii) else mu
    return np.stack([global_mean[t[i]] for i in rows]),np.stack([group[s[i],t[i]] for i in rows])

def verify_profiles(model,fit):
    x=dense(fit.X); n=fit.n_obs
    l=np.asarray(model.adata_manager.get_from_registry(REGISTRY_KEYS.LABELS_KEY)).reshape(-1)
    ct=np.stack([x[l==t].mean(0) for t in range(model.module.n_labels)])
    np.testing.assert_allclose(model.module.ct_profiles.detach().cpu().numpy().reshape(ct.shape),ct,atol=2e-6,rtol=2e-6)
    if isinstance(model,AMICIBatch):
        b=np.asarray(model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).reshape(-1)
        bt=np.empty((model.module.n_batch,*ct.shape),dtype=np.float32)
        for s in range(model.module.n_batch):
            for t in range(model.module.n_labels):
                m=(b==s)&(l==t); c=int(m.sum()); bt[s,t]=ct[t]+c/(c+HP['kappa'])*(x[m].mean(0)-ct[t]) if c else ct[t]
        np.testing.assert_allclose(model.module.bt_profiles.detach().cpu().numpy(),bt,atol=2e-6,rtol=2e-6)
    print(f'PASS exact train-only profiles ({n} cells)',flush=True)

def train_model(name,cls,master,ix,dist,args,out):
    folder=out/name;folder.mkdir()
    sp=vals(master,'split'); fit=master[sp=='train'].copy(); dev=master[sp!='test'].copy()
    # Use dense float32 for this small panel, reducing sparse neighbor gather overhead.
    for a in (fit,dev): attach_graph(a,master,ix,dist)
    pl.seed_everything(args.seed,workers=True)
    setup_fit(cls,fit)
    kw=dict(n_heads=HP['n_heads'],value_l1_penalty_coef=HP['value_l1_penalty_coef'])
    if cls is AMICIBatch:
        switches=dict(batch_baseline=True,center_residual=True,center_inputs=True)
        if args.variant=='baseline_only': switches.update(center_residual=False,center_inputs=False)
        elif args.variant=='no_baseline': switches['batch_baseline']=False
        elif args.variant=='no_residual_center': switches['center_residual']=False
        elif args.variant=='no_input_center': switches['center_inputs']=False
        kw.update(**switches,kappa=HP['kappa'],min_group_count=HP['min_group_count'])
    model=cls(fit,**kw);verify_profiles(model,fit)
    profile_before={k:v.detach().cpu().clone() for k,v in model.module.named_buffers() if k in ('ct_profiles','bt_profiles')}
    # Transfer registered fields; no reinitialization, no constructor on validation/test.
    model.adata=dev
    assert model.adata is dev and model.adata_manager.adata is dev
    tr=np.flatnonzero(vals(dev,'split')=='train'); va=np.flatnonzero(vals(dev,'split')=='validation')
    audit_loader(model,dev,tr);audit_loader(model,dev,va)
    pl.seed_everything(args.seed,workers=True)
    best=BestValidation(tr,va)
    epochs=args.max_epochs
    save_json(folder/'config.json',dict(model=name,seed=args.seed,max_epochs=epochs,hyperparameters=HP,model_kwargs=kw,train=len(tr),validation=len(va),test=int((sp=='test').sum()),neighbor_context='train only, same slice, different cell type',profile_fit='train only',checkpoint_selection='minimum validation ELBO, pre-final-calibration',score='mean over 8 heads, excludes dummy, not renormalized'))
    print('TRAIN',name,'seed',args.seed,'epochs',epochs,flush=True)
    model.train(max_epochs=epochs,batch_size=HP['batch_size'],external_indexing=[tr,va,np.array([],dtype=int)],shuffle_set_split=False,
        plan_kwargs={'lr':HP['lr']},early_stopping=True,early_stopping_monitor='elbo_validation',early_stopping_patience=HP['patience'],check_val_every_n_epoch=1,use_wandb=False,
        accelerator='gpu' if args.device=='gpu' else 'cpu',devices=1,
        callbacks=[AttentionPenaltyMonitor(start_val=HP['start_val'],end_val=HP['end_val'],epoch_start=HP['epoch_start'],epoch_end=HP['epoch_end'],flavor=HP['flavor']),best])
    assert best.state is not None,'No validation checkpoint selected'
    np.testing.assert_array_equal(np.sort(model.train_indices),np.sort(tr));np.testing.assert_array_equal(np.sort(model.validation_indices),np.sort(va))
    model.module.load_state_dict(best.state);model.module.eval()
    for k,b in profile_before.items(): torch.testing.assert_close(dict(model.module.named_buffers())[k].cpu(),b,rtol=0,atol=0)
    pd.DataFrame(best.rows).to_csv(folder/'validation_history.csv',index=False)
    if isinstance(model.history,dict): pd.concat(list(model.history.values()),axis=1).to_csv(folder/'history.csv')
    save_json(folder/'selected_checkpoint.json',dict(epoch_zero_based=best.epoch,validation_elbo=best.best))
    if cls is AMICIBatch and model.module.center_residual:
        # Vendor calibration computes exact raw residual group means in eval mode.
        # fit has only optimization receivers and senders; never calibrate on dev/full.
        model.calibrate_residual_centering(adata=fit,batch_size=128)
        model.technical_shift_table().to_csv(folder/'section_type_baseline_shift.csv')
        _,r,_,_=readout(model,fit,np.arange(fit.n_obs))
        for ids in fit.obs.groupby(['slice','cell_type'],observed=True).indices.values():
            assert np.max(np.abs(r[ids].mean(0)))<2e-5,'Train residual means not centered'
        print('PASS train-only residual calibration',flush=True)
    model.save(str(folder/'model'),overwrite=False)
    # Checkpoint's data registry belongs to dev; recreate graphs using this adapter for reload.
    torch.save(model.module.state_dict(),folder/'module_state.pt')
    # Now and only now attach test data. No model parameters are fit on this object.
    full=master.copy();attach_graph(full,master,ix,dist)
    full=model._validate_anndata(full)
    test=np.flatnonzero(sp=='test');audit_loader(model,full,test)
    rows_out=[];baseline_out=[];names=master.obs_names.to_numpy();x=dense(master.X)
    for split in ('train','validation','test'):
        a=full if split=='test' else dev
        rows=np.flatnonzero(vals(a,'split')==split); rr=master.obs_names.get_indexer(a.obs_names[rows])
        p,r,h,d=readout(model,a,rows); g,b=baseline_vectors(master,rr,np.flatnonzero(sp=='train'))
        for section in ('all','Slice_8','Slice_9'):
            sel=np.ones(len(rr),bool) if section=='all' else vals(master,'slice')[rr]==section
            y=x[rr[sel]]
            rows_out.append(dict(split=split,section=section,n=int(sel.sum()),mse=float(np.mean((p[sel]-y)**2)),mean_dummy_attention=float(d[sel].mean()),mean_real_attention_mass=float(h[sel].sum(axis=2).mean())))
            for bn,pb in [('global_type_mean',g),('shrunk_section_type_mean',b)]:
                baseline_out.append(dict(split=split,section=section,baseline=bn,mse=float(np.mean((pb[sel]-y)**2)),n=int(sel.sum())))
        if split=='test':
            pd.DataFrame(p,index=names[rr],columns=master.var_names).to_csv(folder/'predictions.csv',index_label='cell_id')
            pd.DataFrame(r,index=names[rr],columns=master.var_names).to_csv(folder/'residuals.csv',index_label='cell_id')
            e=pd.DataFrame(dict(receiver_id=np.repeat(names[rr],HP['n_neighbors']),sender_id=names[ix[rr].ravel()],score=h.mean(axis=1).ravel(),distance=dist[rr].ravel()))
            e.to_csv(folder/'edges.csv',index=False)
            np.savez_compressed(folder/'head_attention.npz',receiver_ids=names[rr].astype(str),sender_ids=names[ix[rr]].astype(str),attention=h,dummy_attention=d)
    pd.DataFrame(rows_out).to_csv(folder/'reconstruction.csv',index=False)
    pd.DataFrame(baseline_out).to_csv(folder/'mean_baselines.csv',index=False)
    print(pd.DataFrame(rows_out).to_string(index=False),flush=True)
    (folder/'TRAIN_AND_EXPORT_DONE').write_text('ok\n')
    del model;torch.cuda.empty_cache()

def spatial_diagnostics(master,ix,out):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    typ=vals(master,'cell_type');sl=vals(master,'slice');sp=vals(master,'split');names=master.obs_names.to_numpy()
    tr=np.flatnonzero(sp=='train');k=ix.shape[1]
    # Select pairs using training receiver support only, irrespective of trained weights.
    support=pd.DataFrame(dict(slice=np.repeat(sl[tr],k),receiver_type=np.repeat(typ[tr],k),sender_type=typ[ix[tr].ravel()],receiver_id=np.repeat(names[tr],k))).drop_duplicates()
    w=support.groupby(['sender_type','receiver_type','slice']).size().unstack('slice',fill_value=0)
    w['min_support']=w.min(axis=1);w=w.sort_values('min_support',ascending=False,kind='stable');w.to_csv(out/'training_pair_support.csv')
    chosen=w[w.min_support>0].head(3).index.tolist();assert len(chosen)>0;meta=master.obs[['slice','cell_type']].copy();meta.index=meta.index.astype(str)
    tables={};stats=[]
    for model in ('amici','amicibatch'):
        e=pd.read_csv(out/model/'edges.csv',dtype={'receiver_id':str,'sender_id':str});e['slice']=meta.loc[e.receiver_id,'slice'].astype(str).to_numpy();e['receiver_type']=meta.loc[e.receiver_id,'cell_type'].astype(str).to_numpy();e['sender_type']=meta.loc[e.sender_id,'cell_type'].astype(str).to_numpy()
        rr=e.groupby(['slice','sender_type','receiver_type','receiver_id']).score.mean().reset_index();tables[model]=rr
        ss=rr.groupby(['slice','sender_type','receiver_type']).score.agg(['size','mean','std']).reset_index();ss['model']=model;stats.append(ss)
    pd.concat(stats).to_csv(out/'interaction_heterogeneity.csv',index=False)
    xy=np.asarray(master.obsm['spatial']);
    for j,(sender,receiver) in enumerate(chosen,1):
        z={m:rr[(rr.sender_type==sender)&(rr.receiver_type==receiver)] for m,rr in tables.items()}
        vmax=max([float(d.score.max()) for d in z.values() if len(d)]+[1e-12]);fig,axes=plt.subplots(2,2,figsize=(10,9),constrained_layout=True)
        for i,(m,rr) in enumerate(z.items()):
            for c,s in enumerate(['Slice_8','Slice_9']):
                ax=axes[i,c];bg=xy[sl==s];ax.scatter(bg[:,0],bg[:,1],s=1,c='lightgrey',alpha=.4)
                q=rr[rr['slice']==s]; ids=master.obs_names.get_indexer(q.receiver_id);assert (ids>=0).all()
                sc=ax.scatter(xy[ids,0],xy[ids,1],c=q.score,s=12,cmap='viridis',vmin=0,vmax=vmax);ax.set(title=f'{m} | {s} | n={len(ids)}',aspect='equal');ax.set_axis_off()
        fig.colorbar(sc,ax=axes,label='Mean attention to sender-type neighbors');fig.suptitle(f'{sender} → {receiver} (training-support selected)');fig.savefig(out/f'spatial_pair_{j}.png',dpi=220);plt.close(fig)
    save_json(out/'spatial_pairs.json',[dict(sender=s,receiver=r) for s,r in chosen])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=22);p.add_argument('--max-epochs',type=int,default=HP['max_epochs']);p.add_argument('--smoke-test',action='store_true');p.add_argument('--device',choices=['gpu','cpu'],default='gpu');p.add_argument('--audit-only',action='store_true');p.add_argument('--variant',required=True,choices=['baseline_only','no_baseline','no_residual_center','no_input_center']);p.add_argument('--baseline-run',required=True);args=p.parse_args()
    if args.smoke_test: args.max_epochs=min(args.max_epochs,2)
    assert args.max_epochs>0
    torch.set_num_threads(2)
    if not args.audit_only and args.device=='gpu' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; check nvidia-smi')
    a=ad.read_h5ad(args.data);a.X=np.ascontiguousarray(dense(a.X),dtype=np.float32)
    assert a.shape==(11483,155) and a.obs_names.is_unique and a.var_names.is_unique
    assert np.isfinite(a.X).all() and (a.X>=0).all()
    assert a.uns.get('expression_provenance')=='normalized','Expected prepared log1p normalized measurements'
    assert set(vals(a,'slice'))=={'Slice_8','Slice_9'} and (vals(a,'batch')==vals(a,'slice')).all()
    assert a.obs['split'].value_counts().to_dict()=={'train':9225,'validation':1129,'test':1129}
    assert set(vals(a,'cell_type'))==set(vals(a[vals(a,'split')=='train'],'cell_type'))
    assert np.asarray(a.obsm['spatial']).shape==(a.n_obs,2) and np.isfinite(a.obsm['spatial']).all()
    if 'external_indexing' not in inspect.signature(AMICI.train).parameters: raise RuntimeError('Installed AMICI.train lacks external_indexing; do not create new splits')
    if not isinstance(getattr(AMICI,'adata',None),property) or AMICI.adata.fset is None: raise RuntimeError('Installed scVI does not expose model.adata setter; cannot safely transfer fixed validation data')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    ix,dist=graph(a,HP['n_neighbors']);np.savez_compressed(out/'neighbor_graph.npz',cell_ids=a.obs_names.to_numpy().astype(str),neighbor_idx=ix,distances=dist)
    a.obs[['slice','cell_type','split']].to_csv(out/'splits.csv',index_label='cell_id')
    source_paths=[Path(__file__),Path(inspect.getfile(AMICI)),Path(inspect.getfile(AMICIBatch)),Path(inspect.getfile(AMICI.train)),HERE.parent/'carly_twoslice'/'run.py',HERE.parent/'carly_twoslice'/'vendor'/'model_params.json',HERE.parent/'carly_twoslice'/'vendor'/'pipeline_config.json']
    save_json(out/'run_manifest.json',dict(args=vars(args),hyperparameters=HP,data_sha256=sha(args.data),source_sha256={str(p):sha(p) for p in source_paths},git_sha=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True).stdout.strip(),amici_import=amici.__file__,torch_version=str(torch.__version__),coordinate_units='native supplied coordinates; physical units not independently verified',data_scope='two adjacent sections of Mouse1; no independent donors, no interaction ground truth'))
    print('PASS graph',ix.shape,'all senders training-only, same slice, other cell type',flush=True)
    if args.audit_only:
        print('AUDIT DONE: no model training',flush=True);return
    # Reuse the existing paired AMICI baseline only after matching its inputs and training settings.
    ref=Path(args.baseline_run).resolve()
    assert (ref/'PAIR_DONE').is_file() and (ref/'amici'/'TRAIN_AND_EXPORT_DONE').is_file()
    old=json.loads((ref/'run_manifest.json').read_text())
    assert old['data_sha256']==sha(args.data) and old['hyperparameters']==HP
    for key in ('seed','max_epochs','device','smoke_test'):
        assert old['args'][key]==getattr(args,key), f'Baseline mismatch: {key}'
    current=json.loads((out/'run_manifest.json').read_text())
    for path,digest in current['source_sha256'].items():
        if Path(path).resolve()!=Path(__file__).resolve():
            assert old['source_sha256'].get(path)==digest, f'Baseline source mismatch: {path}'
    with np.load(ref/'neighbor_graph.npz',allow_pickle=False) as old_graph:
        np.testing.assert_array_equal(old_graph['cell_ids'],a.obs_names.to_numpy().astype(str))
        np.testing.assert_array_equal(old_graph['neighbor_idx'],ix)
        np.testing.assert_array_equal(old_graph['distances'],dist)
    dst=out/'amici';dst.mkdir()
    copied={}
    for f in ('predictions.csv','edges.csv','config.json','reconstruction.csv','mean_baselines.csv','selected_checkpoint.json','TRAIN_AND_EXPORT_DONE'):
        shutil.copy2(ref/'amici'/f,dst/f);copied[f]=sha(dst/f)
    save_json(dst/'reused_baseline.json',dict(source=str(ref/'amici'),sha256=copied))
    print('PASS matching seed, hyperparameters, sources and exact neighbor graph; reused AMICI exports',flush=True)
    train_model('amicibatch',AMICIBatch,a,ix,dist,args,out)
    spatial_diagnostics(a,ix,out)
    (out/'PAIR_DONE').write_text('ok\n');print('PAIR DONE',out,flush=True)
if __name__=='__main__':main()
