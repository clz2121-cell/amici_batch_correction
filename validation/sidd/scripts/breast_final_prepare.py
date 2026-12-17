#!/usr/bin/env python3
"""Matched spatial-coherence experiment: same per-type additive shift, different assignment."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import scanpy as sc
from amici import AMICI
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'data/raw/breast_cancer_42.h5ad'
P=ROOT/'results/carly_pc1_amici_trial/shift_2_seed_0/carly_pc1_full.h5ad'
S=ROOT/'results/clean_baseline/manifests/splits.csv'
D=ROOT/'data/processed/final_validation'; D.mkdir(parents=True,exist_ok=True)
R=ROOT/'results/breast_final_validation'; R.mkdir(parents=True,exist_ok=True)
def dense(x): return x.toarray() if hasattr(x,'toarray') else np.asarray(x)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()
clean=sc.read_h5ad(C); distorted=sc.read_h5ad(P)
assert clean.shape==distorted.shape==(38845,500)
np.testing.assert_array_equal(clean.obs_names,distorted.obs_names)
np.testing.assert_array_equal(clean.var_names,distorted.var_names)
np.testing.assert_array_equal(clean.obsm['spatial'],distorted.obsm['spatial'])
for col in ['cell_type','subtype']:
    np.testing.assert_array_equal(clean.obs[col].astype(str),distorted.obs[col].astype(str))
sp=pd.read_csv(S); np.testing.assert_array_equal(clean.obs_names.astype(str),sp.cell_id.astype(str))
split=sp.split.astype(str).to_numpy(); typ=clean.obs.cell_type.astype(str).to_numpy(); sub=clean.obs.subtype.astype(str).to_numpy()
old=distorted.obs.technical_batch.astype(str).to_numpy(); assert set(old)=={'A','B'}
x=dense(clean.X); y=dense(distorted.X); np.testing.assert_array_equal(x[old=='A'],y[old=='A'])
assert np.issubdtype(x.dtype,np.floating)
# Use only outer-training paired expression differences to define a fixed simulation vector.
# This is a new signed additive stress test, NOT the exact earlier clipped PC1 data.
vec={}
for t in np.unique(typ):
    m=(typ==t)&(old=='B')&(split!='test')
    assert m.any(),t
    vec[t]=(y[m].astype(np.float64)-x[m]).mean(0)
xy=np.asarray(clean.obsm['spatial']); assert xy.ndim==2 and xy.shape[1]>=2
_,_,vh=np.linalg.svd(xy-xy.mean(0),full_matrices=False); axis=vh[0]
if axis[np.argmax(np.abs(axis))]<0: axis=-axis
projection=(xy-xy.mean(0))@axis
rng=np.random.default_rng(4101)
assign={k:np.full(len(x),'A',dtype='<U1') for k in ['random','spatial']}
# Match affected counts within cell type x biological subtype x fixed split.
strata=pd.DataFrame({'type':typ,'subtype':sub,'split':split})
for _,ix in strata.groupby(['type','subtype','split'],sort=True).indices.items():
    ix=np.asarray(ix); n=int((old[ix]=='B').sum())
    if n==0: continue
    assign['random'][rng.permutation(ix)[:n]]='B'
    assign['spatial'][ix[np.argsort(projection[ix],kind='stable')[-n:]]]='B'
for b in assign.values():
    np.testing.assert_array_equal(pd.crosstab([typ,sub,split],b).to_numpy(),pd.crosstab([typ,sub,split],old).to_numpy())
# Same graph AMICI uses for evaluation, including its exclusion of same-type neighbors.
AMICI.setup_anndata(clean,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
nn=np.asarray(clean.obsm['_nn_idx'],dtype=int); assert nn.shape==(len(x),50)
rows=[]; plots=[]
for layout,b in assign.items():
    z=x.copy()
    for t,v in vec.items():
        m=(typ==t)&(b=='B'); z[m]=x[m]+v
    np.testing.assert_array_equal(z[b=='A'],x[b=='A'])
    delta=z.astype(np.float64)-x
    same=(b[nn]==b[:,None])
    for scope,m in [('all',np.ones(len(b),bool)),('test',split=='test')]:
        rows.append(dict(layout=layout,scope=scope,n=int(m.sum()),affected=int((b[m]=='B').sum()),same_batch_neighbor_fraction=float(same[m].mean()),shift_rms_B=float(np.sqrt(np.mean(delta[m&(b=='B')]**2)))))
    for condition,values in [('clean',x),('shift',z)]:
        out=clean.copy();out.X=values.copy();out.obs['technical_batch']=pd.Categorical(b,categories=['A','B'])
        out.uns['final_validation_simulation']={'layout':layout,'condition':condition,'assignment_seed':4101,'source_pc1_sha256':sha(P),'signed_additive':True}
        path=D/f'{layout}_{condition}.h5ad'
        # Do not rewrite an existing input used by trained checkpoints.
        if path.exists():
            saved=sc.read_h5ad(path); np.testing.assert_array_equal(saved.obs_names,out.obs_names);np.testing.assert_array_equal(saved.obs.technical_batch.astype(str),b);np.testing.assert_array_equal(dense(saved.X),values);del saved
        else:out.write_h5ad(path,compression='gzip')
        del out
    plots.append((layout,b))
audit=pd.DataFrame(rows);audit.to_csv(R/'coherence_audit.csv',index=False);print(audit.to_string(index=False))
q=audit[audit.scope=='all'].set_index('layout');assert q.loc['spatial','same_batch_neighbor_fraction']>q.loc['random','same_batch_neighbor_fraction'],'Spatial contrast not achieved'
np.testing.assert_allclose(q.shift_rms_B.iloc[0],q.shift_rms_B.iloc[1],rtol=1e-5,atol=1e-7)
pd.DataFrame.from_dict(vec,orient='index',columns=clean.var_names).rename_axis('cell_type').to_csv(R/'injected_vectors.csv')
(R/'coherence_config.json').write_text(json.dumps(dict(clean_sha256=sha(C),pc1_sha256=sha(P),splits_sha256=sha(S),assignment_seed=4101,axis=axis.tolist(),strata=['cell_type','subtype','split'],perturbation='mean paired PC1 difference per type from outer train pool, added without clipping'),indent=2))
fig,axs=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
for ax,(layout,b) in zip(axs,plots):
    for label,c in [('A','#4c78a8'),('B','#e69542')]:
        m=b==label;ax.scatter(xy[m,0],xy[m,1],s=1,c=c,label=label,rasterized=True)
    ax.set_title(layout+' | same-batch neighbors '+f"{q.loc[layout,'same_batch_neighbor_fraction']:.1%}");ax.set_aspect('equal');ax.legend(markerscale=5);ax.set_xticks([]);ax.set_yticks([])
fig.savefig(R/'coherence_assignments.png',dpi=180);plt.close(fig)
print('PREPARATION COMPLETE')
