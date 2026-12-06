#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2]/'results/carly_twoslice'
rows=[];recon=[]
for f in sorted((ROOT/'runs').glob('*/*/seed_*/eval_*/interaction_AP.csv')):
    if not (f.parent/'EVAL_DONE').exists():continue
    variant,train,seed,ev,_=f.relative_to(ROOT/'runs').parts
    tags=dict(variant=variant,train=train,seed=int(seed.split('_')[1]),evaluation=ev[5:])
    rows.append(pd.read_csv(f).assign(**tags));recon.append(pd.read_csv(f.parent/'reconstruction.csv').assign(**tags))
if not rows:raise SystemExit('No completed full runs')
d=pd.concat(rows,ignore_index=True);d.to_csv(ROOT/'all_AP.csv',index=False)
pd.concat(recon,ignore_index=True).to_csv(ROOT/'all_reconstruction.csv',index=False)
matched=d[d.train==d.evaluation];summary=matched.groupby(['train','variant','task','scope']).AP.agg(['mean','std','count']);summary.to_csv(ROOT/'summary_AP.csv')
print('\n=== FULL-TISSUE POOLED (Carly protocol) ===');print(summary.loc[summary.index.get_level_values('scope').isin(['pooled','all_pooled'])].round(4).to_string())
print('\n=== HELD-OUT SPATIAL ===');print(summary.loc[summary.index.get_level_values('scope')=='test_pooled'].round(4).to_string())
ref=matched[matched.variant=='original'][['train','seed','task','scope','AP']].rename(columns={'AP':'original_AP'})
g=matched.merge(ref,on=['train','seed','task','scope'],validate='many_to_one');g['gain']=g.AP-g.original_AP;g.to_csv(ROOT/'paired_gains.csv',index=False)
p=matched.pivot(index=['variant','seed','task','scope'],columns='train',values='AP')
if {'clean','induced'}<=set(p.columns):
    p=p.dropna(subset=['clean','induced']).copy();p['change']=p.induced-p.clean
    ref=p.reset_index().query("variant=='original'")[['seed','task','scope','change']].rename(columns={'change':'original_change'})
    p=p.reset_index().merge(ref,on=['seed','task','scope'],validate='many_to_one');p['robustness_gain']=p.change-p.original_change;p.to_csv(ROOT/'paired_robustness.csv',index=False)
    print('\n=== CLEAN TO INDUCED CHANGES ===');print(p[p.scope.isin(['pooled','all_pooled','test_pooled'])].groupby(['variant','task','scope'])[['clean','induced','change','robustness_gain']].mean().round(4).to_string())
print('\n=== FROZEN CROSS-INPUT AP ===');print(d[d.scope.isin(['pooled','all_pooled','test_pooled'])].groupby(['variant','train','evaluation','task','scope']).AP.agg(['mean','std','count']).round(4).to_string())
# Compare head-aggregated edge rankings within each held-out receiver.
def agreement(a,b):
    keys=['cell_idx','neighbor_idx'];x=pd.read_csv(a);y=pd.read_csv(b)
    x=x[x.is_test].merge(y[y.is_test][keys+['amici_scores']],on=keys,suffixes=('_a','_b'),validate='one_to_one').sort_values(keys)
    assert len(x)==3997*50 and x.groupby('cell_idx').size().eq(50).all()
    u=x.amici_scores_a.to_numpy().reshape(-1,50);v=x.amici_scores_b.to_numpy().reshape(-1,50)
    ru=rankdata(u,axis=1);rv=rankdata(v,axis=1);ru-=ru.mean(1,keepdims=True);rv-=rv.mean(1,keepdims=True)
    den=np.linalg.norm(ru,axis=1)*np.linalg.norm(rv,axis=1);rho=np.divide((ru*rv).sum(1),den,out=np.full(len(den),np.nan),where=den>0)
    tu=np.argsort(-u,axis=1,kind='stable')[:,:5];tv=np.argsort(-v,axis=1,kind='stable')[:,:5];shared=(tu[:,:,None]==tv[:,None,:]).any(2).sum(1)
    jac=shared/(10-shared);return dict(spearman=float(np.nanmean(rho)),top5_jaccard=float(jac.mean()),n_receivers=len(jac),undefined_ranks=int(np.isnan(rho).sum()))
fr=[]
for v in ['original','baseline']:
 for seed in sorted(d.seed.unique()):
  for t in ['clean','induced']:
   base=ROOT/'runs'/v/t/f'seed_{seed}'
   a=base/'eval_clean/edge_scores.csv.gz';b=base/'eval_induced/edge_scores.csv.gz'
   if a.exists() and b.exists():fr.append(dict(variant=v,train=t,seed=seed,**agreement(a,b)))
if fr:
 f=pd.DataFrame(fr);f.to_csv(ROOT/'frozen_attention_agreement.csv',index=False);print('\n=== FROZEN ATTENTION AGREEMENT ===');print(f.round(4).to_string(index=False))
print('\nSaved summaries in',ROOT)
