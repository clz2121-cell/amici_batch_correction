#!/usr/bin/env python3
"""Aggregate paired seeds; preserve distinct full-tissue gene and held-out spatial endpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; OLD=ROOT/'results/breast_carly_baseline'; R=ROOT/'results/breast_final_validation'; R.mkdir(parents=True,exist_ok=True)
F=R/'figures'; F.mkdir(exist_ok=True)
rows=[]
for root in [OLD,R]:
    for f in sorted(root.glob('*/*/seed_*/interaction_AP.csv')):
        dataset,variant,seed,_=f.relative_to(root).parts
        if dataset not in ['clean','pc1','lognormal_sigma1','random_clean','random_shift','spatial_clean','spatial_shift']:continue
        d=pd.read_csv(f);assert (d.dataset==dataset).all();assert (d.train_seed==int(seed.split('_')[-1])).all();d['variant']=variant;rows.append(d)
if rows:
    df=pd.concat(rows,ignore_index=True);assert not df.duplicated(['dataset','variant','train_seed','task','scope']).any()
    df.to_csv(R/'all_AP.csv',index=False)
    a=df[(df.scope=='pooled')&df.task.isin(['gene','sender_geometric','receiver_pooled_test'])]
    summary=a.groupby(['dataset','variant','task']).AP.agg(['mean','std','count']);summary.to_csv(R/'summary_AP.csv');print('\n=== POOLED AP ===\n',summary.round(4).to_string())
    p=a.pivot(index=['dataset','train_seed','task'],columns='variant',values='AP');g=[]
    for v in p.columns:
        if v!='original' and 'original' in p:
            x=(p[v]-p.original).dropna().rename('gain').reset_index();x['variant']=v;g.append(x)
    if g:
        gains=pd.concat(g,ignore_index=True);gains.to_csv(R/'paired_gains.csv',index=False); print('\n=== PAIRED GAINS ===\n',gains.groupby(['dataset','variant','task']).gain.agg(['mean','std','count']).round(4).to_string())
    # For each model/layout, compute shifted minus clean at fixed training seed.
    pairs=[]
    for layout in ['random','spatial']:
        q=a[a.dataset.isin([layout+'_clean',layout+'_shift'])].pivot(index=['variant','train_seed','task'],columns='dataset',values='AP')
        if {layout+'_clean',layout+'_shift'}.issubset(q.columns):
            z=(q[layout+'_shift']-q[layout+'_clean']).dropna().rename('change').reset_index();z['layout']=layout;pairs.append(z)
    if pairs:
        change=pd.concat(pairs,ignore_index=True);change.to_csv(R/'coherence_changes.csv',index=False)
        print('\n=== COHERENCE: SHIFT MINUS CLEAN ===\n',change.groupby(['layout','variant','task']).change.agg(['mean','std','count']).round(4).to_string())
        w=change.pivot(index=['variant','train_seed','task'],columns='layout',values='change')
        if {'random','spatial'}.issubset(w.columns):
            w['spatial_minus_random']=w.spatial-w.random;w.to_csv(R/'coherence_paired_contrast.csv');print('\n=== SPATIAL MINUS RANDOM CHANGE ===\n',w.groupby(level=['variant','task']).spatial_minus_random.agg(['mean','std','count']).round(4).to_string())
        b=change.pivot(index=['layout','train_seed','task'],columns='variant',values='change')
        if {'baseline','original'}.issubset(b.columns):
            b['robustness_gain']=b.baseline-b.original;b.to_csv(R/'coherence_robustness.csv')
    # paired seed dots, not misleading uncertainty for a one-seed pilot
    for name,ds in [('architecture',['clean','pc1','lognormal_sigma1']),('coherence',['random_clean','random_shift','spatial_clean','spatial_shift'])]:
        fig,axs=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
        for ax,task in zip(axs,['gene','sender_geometric','receiver_pooled_test']):
            z=a[(a.task==task)&a.dataset.isin(ds)]; variants=[v for v in ['original','baseline','mean_pre','baseline_sender'] if v in z.variant.unique()]
            for j,v in enumerate(variants):
                for i,d in enumerate(ds):
                    vals=z[(z.dataset==d)&(z.variant==v)].AP.dropna();pos=i+(j-(len(variants)-1)/2)*.18
                    if len(vals):
                        ax.scatter(np.full(len(vals),pos),vals,s=18,alpha=.65,color=f'C{j}');ax.scatter(pos,vals.mean(),marker='_',s=130,color=f'C{j}',label=v if i==0 else None)
            ax.set_xticks(range(len(ds)),ds,rotation=30,ha='right');ax.set_ylim(0,1);ax.set_title(task);ax.set_ylabel('Average precision');ax.legend(fontsize=7)
        fig.savefig(F/f'{name}_AP.png',dpi=180);plt.close(fig)
# Group-average difference-in-differences diagnostic. Full per-cell arrays saved separately.
rows=[]
def quality(x,y):
    rms=lambda v:float(np.sqrt(np.mean(v.astype(np.float64)**2)))
    return dict(rms=rms(x),true_rms=rms(y),RMSE=rms(x-y),corr=float(np.corrcoef(x,y)[0,1]) if np.std(x)>1e-12 and np.std(y)>1e-12 else np.nan)
def gap(z,k,t):
    a=(z['cell_type']==t)&(z['batch']=='A'); b=(z['cell_type']==t)&(z['batch']=='B')
    if not a.any() or not b.any():return None
    return z[k][b].mean(0)-z[k][a].mean(0)
for root,comparisons in [(R/'diagnostics_existing',[('clean','pc1'),('clean','lognormal_sigma1')]),(R,[('clean','pc1'),('clean','lognormal_sigma1'),('random_clean','random_shift'),('spatial_clean','spatial_shift')])]:
    for clean,shift in comparisons:
        for f in sorted((root/shift).glob('*/seed_*/heldout_components.npz')):
            variant,seed=f.parent.parent.name,f.parent.name; q=root/clean/variant/seed/f.name
            if not q.exists():continue
            with np.load(q) as c,np.load(f) as d:
                for k in ['cell_ids','genes','cell_type','batch']:np.testing.assert_array_equal(c[k],d[k])
                for t in np.unique(d['cell_type']):
                    y=gap(d,'injected',t)
                    if y is None:continue
                    y=y-gap(c,'injected',t)
                    for k in ['residual','applied_baseline']:
                        x=gap(d,k,t)-gap(c,k,t)
                        rows.append(dict(dataset=shift,variant=variant,seed=seed,cell_type=t,component=k,**quality(x,y)))
if rows:
    d=pd.DataFrame(rows);d.to_csv(R/'shift_attribution_by_type.csv',index=False)
    s=d.groupby(['dataset','variant','component'])[['rms','true_rms','RMSE','corr']].mean();s.to_csv(R/'shift_attribution_summary.csv');print('\n=== SHIFT ATTRIBUTION (unweighted cell-type averages) ===\n',s.round(4).to_string())
    for ds in d.dataset.unique():
        z=d[(d.dataset==ds)&(d.component=='residual')].groupby(['variant','seed']).rms.mean().unstack(0)
        ax=z.plot(kind='bar',figsize=(7,4));ax.set_ylabel('Mean group residual shift RMS');ax.set_title(ds);ax.figure.tight_layout();ax.figure.savefig(F/f'{ds}_residual_shift.png',dpi=180);plt.close(ax.figure)
print('\nOutputs:',R)
