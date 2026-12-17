import argparse,json,re
from pathlib import Path
import anndata as ad
import numpy as np,pandas as pd
from scipy import sparse

def dense(x): return x.toarray() if sparse.issparse(x) else np.asarray(x)
def read(path): return ad.read_h5ad(path)
def describe(path):
    a=read(path); print('\nFILE',path,'SHAPE',a.shape,'LAYERS',list(a.layers),'OBSM',list(a.obsm),'UNS',list(a.uns),'RAW',a.raw is not None)
    for k in a.obs:
        v=a.obs[k]; print('obs',k,'unique',v.nunique(), 'examples',v.astype(str).unique()[:20].tolist())
    for k,x in [('X',a.X),*a.layers.items()]:
        v=dense(x[:min(1000,a.n_obs)]); print(k,'min/max',v.min(),v.max(),'integer-like',np.allclose(v,np.round(v)))

def slice_name(x):
    m=re.fullmatch(r'(?:slice[_ -]?)?(\d+)',str(x).strip(),re.I)
    return 'Slice_'+m.group(1) if m else str(x)

def main():
    p=argparse.ArgumentParser(); p.add_argument('files',nargs='+'); p.add_argument('--inspect',action='store_true'); p.add_argument('--slice-key'); p.add_argument('--file-slices',nargs='+'); p.add_argument('--type-key'); p.add_argument('--coord-key',default='spatial'); p.add_argument('--coord-cols',nargs=2); p.add_argument('--layer',default='X'); p.add_argument('--expression',choices=['counts','normalized','log1p']); p.add_argument('--target-sum',type=float,default=1e4); p.add_argument('--out'); p.add_argument('--seed',type=int,default=22); p.add_argument('--min-group',type=int,default=30); a=p.parse_args()
    if a.inspect:
        for f in a.files: describe(f)
        return
    if not(a.type_key and a.expression and a.out and (a.slice_key or a.file_slices)): p.error('Specify type, section, expression provenance and output explicitly')
    if a.file_slices and len(a.file_slices)!=len(a.files): p.error('One --file-slices value per file')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); items=[]
    for i,f in enumerate(a.files):
        d=read(f); assert d.var_names.is_unique,'Duplicate gene IDs'
        section=d.obs[a.slice_key].map(slice_name) if a.slice_key else pd.Series(slice_name(a.file_slices[i]),index=d.obs_names)
        chosen=section.isin(['Slice_8','Slice_9']); d=d[chosen.to_numpy()].copy(); section=section[chosen]
        if not len(d): continue
        types=d.obs[a.type_key]; assert not types.isna().any(),'Missing cell-type labels'
        xy=d.obs[a.coord_cols].to_numpy() if a.coord_cols else np.asarray(d.obsm[a.coord_key]); assert xy.shape==(len(d),2) and np.isfinite(xy).all()
        x=dense(d.X if a.layer=='X' else d.layers[a.layer]).astype('float32'); assert np.isfinite(x).all() and (x>=0).all()
        if a.expression=='counts':
            assert np.allclose(x,np.round(x)),'Counts requested but expression is fractional'
            counts=x.copy(); totals=x.sum(1); x=np.log1p(x*a.target_sum/np.maximum(totals[:,None],1))
        elif a.expression=='normalized': x=np.log1p(x)
        obs=pd.DataFrame({'slice':section.astype(str).to_numpy(),'cell_type':types.astype(str).to_numpy()},index=[f'{s}:{j}:{name}' for j,(s,name) in enumerate(zip(section,d.obs_names))]); obs.index=obs.index.map(lambda n:f'{i}:{n}')
        z=ad.AnnData(sparse.csr_matrix(x),obs=obs,var=pd.DataFrame(index=d.var_names.copy()),obsm={'spatial':xy});
        if a.expression=='counts': z.layers['counts']=sparse.csr_matrix(counts)
        items.append(z)
    assert items,'No selected sections'; common=items[0].var_names
    for z in items: assert set(z.var_names)==set(common),'Gene panels differ; audit before continuing'
    d=ad.concat([z[:,common].copy() for z in items],join='inner'); assert set(d.obs['slice'])=={'Slice_8','Slice_9'} and d.obs_names.is_unique
    counts=pd.crosstab(d.obs.cell_type,d.obs['slice']); counts.to_csv(out/'composition_counts.csv'); print(counts)
    keep=counts.index[(counts>=a.min_group).all(axis=1)]; assert len(keep)>=2,'Insufficient shared cell types'
    # Keep rare types in tissue as neighbors; assign rare groups to train only if needed.
    rng=np.random.default_rng(a.seed); split=np.full(len(d),'train',dtype='<U10')
    for (s,t),ix in d.obs.groupby(['slice','cell_type'],observed=True).indices.items():
        ix=rng.permutation(ix)
        if len(ix)>=a.min_group:
            n=max(1,int(len(ix)*.1)); split[ix[:n]]='test'; split[ix[n:2*n]]='validation'
    d.obs['split']=pd.Categorical(split); d.obs['train_test_split']=pd.Categorical(np.where(split=='test','test','train')); d.obs['cell_type']=d.obs.cell_type.astype('category'); d.obs['slice']=d.obs['slice'].astype('category'); d.obs['batch']=d.obs['slice'].copy()
    d.uns['expression_provenance']=a.expression
    d.uns['source_files']=list(a.files)
    d.obs[['slice','cell_type','split']].to_csv(out/'splits.csv',index_label='cell_id'); d.write_h5ad(out/'pilot.h5ad'); (out/'config.json').write_text(json.dumps(vars(a),indent=2)); print(d, d.obs.split.value_counts(), 'shared types >= threshold:',list(keep))
if __name__=='__main__': main()
