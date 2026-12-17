import argparse
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,scanpy as sc
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
from scipy import sparse
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=22);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
d=sc.read_h5ad(a.data); sc.pp.pca(d,n_comps=min(30,d.n_vars-1,d.n_obs-1),random_state=a.seed);sc.pp.neighbors(d,n_neighbors=15,use_rep='X_pca',random_state=a.seed);sc.tl.umap(d,random_state=a.seed)
fig=sc.pl.umap(d,color=['slice','cell_type'],show=False,return_fig=True);fig.savefig(out/'umap.png',dpi=220,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,6)); types=sorted(d.obs.cell_type.unique()); colors=dict(zip(types,plt.get_cmap('tab20').colors));
for ax,s in zip(axes,sorted(d.obs['slice'].unique())):
    for t in types:
        mask=(d.obs['slice']==s)&(d.obs.cell_type==t);xy=d.obsm['spatial'][mask];ax.scatter(*xy.T,s=2,c=[colors[t]],label=t)
    ax.set_title(str(s));ax.set_aspect('equal');ax.set_xlabel('Native x');ax.set_ylabel('Native y')
axes[-1].legend(bbox_to_anchor=(1.02,1),loc='upper left',markerscale=3,fontsize=7);fig.savefig(out/'spatial_types.png',dpi=220,bbox_inches='tight');plt.close(fig)
ct=pd.crosstab(d.obs['slice'],d.obs.cell_type,normalize='index');ax=ct.plot.bar(stacked=True,figsize=(10,5),color=[colors[t] for t in ct.columns]);ax.set_ylabel('Cell fraction');ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=7);ax.figure.savefig(out/'composition.png',dpi=220,bbox_inches='tight');plt.close(ax.figure)
x=d.X.toarray() if sparse.issparse(d.X) else np.asarray(d.X);rows=[]; shifts=[];rng=np.random.default_rng(a.seed)
for t in types:
    ix=np.where(d.obs.cell_type.to_numpy()==t)[0]; ss=d.obs['slice'].astype(str).to_numpy()[ix]; groups=np.unique(ss,return_counts=True)
    if len(groups[0])!=2 or min(groups[1])<30:continue
    pc=d.obsm['X_pca'][ix]; k=min(15,len(ix)-1); nn=NearestNeighbors(n_neighbors=k).fit(pc).kneighbors(return_distance=False); obs=(ss[nn]==ss[:,None]).mean(); expected=sum(n*(n-1) for n in groups[1])/(len(ix)*(len(ix)-1)); sub=rng.choice(len(ix),size=min(2000,len(ix)),replace=False); sil=silhouette_score(pc[sub],ss[sub]) if len(set(ss[sub]))==2 else np.nan
    delta=x[ix[ss=='Slice_9']].mean(0)-x[ix[ss=='Slice_8']].mean(0); rows.append(dict(cell_type=t,n8=int((ss=='Slice_8').sum()),n9=int((ss=='Slice_9').sum()),silhouette=sil,same_slice_fraction=obs,expected=expected,enrichment=obs/expected,rms_mean_shift=np.sqrt(np.mean(delta**2))));shifts.extend(dict(cell_type=t,gene=g,mean9_minus_mean8=v) for g,v in zip(d.var_names,delta))
r=pd.DataFrame(rows);r.to_csv(out/'within_type_variation.csv',index=False);pd.DataFrame(shifts).to_csv(out/'gene_mean_shifts.csv',index=False);print(r.to_string(index=False));
if not r.empty:
    ax=r.set_index('cell_type').enrichment.plot.bar(figsize=(9,4));ax.axhline(1,color='black',ls='--');ax.set_ylabel('Same-section neighbor enrichment');ax.figure.tight_layout();ax.figure.savefig(out/'section_enrichment.png',dpi=220);plt.close(ax.figure)
