#!/usr/bin/env python3
"""Known-shift diagnostic and spatial receiver maps; truth is not used in training."""
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
D=ROOT/'data/carly_twoslice';R=ROOT/'results/carly_twoslice';F=R/'figures';F.mkdir(parents=True,exist_ok=True)
a=sc.read_h5ad(D/'3ct_twoslice_40.h5ad');b=sc.read_h5ad(D/'3ct_twoslice_40_induced.h5ad')
def dense(x):return x.toarray() if hasattr(x,'toarray') else np.asarray(x)
delta=dense(b.X)-dense(a.X);types=a.obs.leiden.astype(str).to_numpy();batch=a.obs.batch.astype(str).to_numpy();genes=a.var_names.tolist()
true={t:delta[(batch=='B')&(types==t)].mean(0) for t in sorted(set(types))}
def gap(path,typ,slcol):
 d=pd.read_csv(path,dtype={'cell_type':str});d=d[d.cell_type==typ].set_index(slcol)
 return d.loc['B',genes].to_numpy(float)-d.loc['A',genes].to_numpy(float)
def quality(x,y):
 return {'RMSE':float(np.sqrt(np.mean((x-y)**2))),'corr':float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else np.nan,'rms':float(np.sqrt(np.mean(x*x)))}
rows=[]
for v in sorted((R/'runs').glob('*')):
 for f in sorted((v/'induced').glob('seed_*/eval_induced/residual_group_vectors_test.csv')):
  if not (f.parent/'EVAL_DONE').exists():continue
  seed=f.parents[1].name;clean=v/'clean'/seed/'eval_clean/residual_group_vectors_test.csv'
  if not clean.exists():continue
  for t,y in true.items():
   # Difference-in-differences: residual B-A under induction minus same clean residual B-A.
   x=gap(f,t,'slice')-gap(clean,t,'slice')
   rows.append(dict(variant=v.name,seed=seed,cell_type=t,component='predicted_residual',**quality(x,y)))
   p=f.parents[1]/'technical_shift.csv';q=clean.parents[1]/'technical_shift.csv'
   if p.exists() and q.exists():
    x=gap(p,t,'slice_id')-gap(q,t,'slice_id')
    # Baseline-only tables show actual batch baselines; legacy off/residual/neighbor
    # still store an unused table, so do not describe those as applied corrections.
    if v.name in ['baseline','legacy_baseline','baseline_residual','baseline_neighbor','full']:
     rows.append(dict(variant=v.name,seed=seed,cell_type=t,component='applied_baseline',**quality(x,y)))
if rows:
 df=pd.DataFrame(rows);df.to_csv(R/'shift_attribution_diagnostic.csv',index=False)
 print(df.groupby(['variant','component'])[['RMSE','corr','rms']].mean().round(4).to_string())
# Spatial maps at fixed seed, all cells; rank scores to compare within slice.
from scipy.stats import rankdata
coords=np.asarray(a.obsm['spatial']);gt=pd.read_csv(D/'ground_truth_receiver_subtypes.csv').set_index('cell_idx').loc[a.obs_names,'class'].to_numpy()
for sl in ['A','B']:
 mask=batch==sl;fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
 axes[0].scatter(coords[mask,0],coords[mask,1],c=gt[mask],s=1,vmin=0,vmax=1);axes[0].set_title('Ground truth')
 for ax,v in zip(axes[1:],['original','baseline']):
  p=R/'runs'/v/'induced'/'seed_22'/'eval_induced'/'receiver_scores.csv'
  if p.exists():
   scores=pd.read_csv(p).set_index('cell_idx').loc[a.obs_names,'amici_scores'].to_numpy()[mask]
   im=ax.scatter(coords[mask,0],coords[mask,1],c=rankdata(scores)/len(scores),s=1,vmin=0,vmax=1);fig.colorbar(im,ax=ax,shrink=.65);ax.set_title(v+' (rank percentile)')
  else:ax.set_title(v+' (missing run)')
 for ax in axes:ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
 fig.suptitle('Slice '+sl+' | induced | training seed 22');fig.savefig(F/f'receiver_slice_{sl}.png',dpi=180);plt.close(fig)
print('Diagnostic outputs:',R)
