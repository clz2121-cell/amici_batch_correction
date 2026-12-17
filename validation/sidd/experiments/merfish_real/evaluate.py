"""Score exports from the existing paired models, not a replacement model."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd,anndata as ad
from scipy.stats import spearmanr
from scipy import sparse
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--run',required=True);p.add_argument('--min-receivers',type=int,default=10);p.add_argument('--top-k',type=int,default=10);a=p.parse_args();root=Path(a.run);d=ad.read_h5ad(a.data);obs=d.obs.copy();obs.index=obs.index.astype(str);test=obs.index[obs['split']=='test']; all_metrics=[]; networks=[]; edge_tables={}
for model in ['amici','amicibatch']:
    folder=root/model; pred=pd.read_csv(folder/'predictions.csv',index_col='cell_id');pred.index=pred.index.astype(str);assert pred.index.is_unique and set(pred.index)==set(test) and list(pred.columns)==list(d.var_names)
    pred=pred.loc[test].to_numpy();truth=d[test].X;truth=truth.toarray() if sparse.issparse(truth) else np.asarray(truth);assert np.isfinite(pred).all(); err=((pred-truth)**2).mean(1)
    for s in ['all','Slice_8','Slice_9']:
        sel=np.ones(len(test),bool) if s=='all' else obs.loc[test,'slice'].to_numpy()==s;all_metrics.append(dict(model=model,metric='mse',section=s,value=err[sel].mean(),n=int(sel.sum())))
    e=pd.read_csv(folder/'edges.csv',dtype={'receiver_id':str,'sender_id':str}); assert {'receiver_id','sender_id','score'}.issubset(e.columns);assert not e.duplicated(['receiver_id','sender_id']).any();assert np.isfinite(e.score).all() and (e.score>=0).all();assert set(e.receiver_id)==set(test) and set(e.sender_id)<=set(obs.index);assert (e.receiver_id!=e.sender_id).all()
    e['slice']=obs.loc[e.receiver_id,'slice'].astype(str).to_numpy();assert np.array_equal(e['slice'].to_numpy(),obs.loc[e.sender_id,'slice'].astype(str).to_numpy()),'Cross-section edge';e['receiver_type']=obs.loc[e.receiver_id,'cell_type'].astype(str).to_numpy();e['sender_type']=obs.loc[e.sender_id,'cell_type'].astype(str).to_numpy();edge_tables[model]=e
    # Equal weight per eligible receiver, conditional on presence of sender type.
    rr=e.groupby(['slice','sender_type','receiver_type','receiver_id']).score.mean().reset_index();n=rr.groupby(['slice','sender_type','receiver_type']).score.agg(['mean','size']).reset_index().rename(columns={'mean':'strength','size':'n_receivers'});n['model']=model;networks.append(n)
assert set(map(tuple,edge_tables['amici'][['receiver_id','sender_id']].to_numpy()))==set(map(tuple,edge_tables['amicibatch'][['receiver_id','sender_id']].to_numpy())), 'Candidate edges differ between models'
network=pd.concat(networks,ignore_index=True);network.to_csv(root/'interaction_strengths.csv',index=False)
keys=['sender_type','receiver_type']; eligible=None
for n in networks:
    w=n.pivot(index=keys,columns='slice',values='n_receivers').dropna(); ids=w.index[(w>=a.min_receivers).all(axis=1)];eligible=ids if eligible is None else eligible.intersection(ids)
assert len(eligible)>=3,'Too few comparable type pairs';k=min(a.top_k,len(eligible));fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,n in zip(axes,networks):
    model=n.model.iloc[0];w=n.pivot(index=keys,columns='slice',values='strength').loc[eligible].sort_index();x=w['Slice_8'];y=w['Slice_9'];rho=spearmanr(x,y).statistic; topx=set(x.sort_values(ascending=False,kind='stable').head(k).index);topy=set(y.sort_values(ascending=False,kind='stable').head(k).index);overlap=len(topx&topy);all_metrics.extend([dict(model=model,metric='spearman',section='8_vs_9',value=rho,n=len(w)),dict(model=model,metric=f'top{k}_overlap_fraction',section='8_vs_9',value=overlap/k,n=len(w))]);ax.scatter(x,y,s=12);ax.set(title=f'{model}: rho={rho:.3f}',xlabel='Slice 8 strength',ylabel='Slice 9 strength');w.to_csv(root/f'{model}_comparable_pairs.csv')
fig.tight_layout();fig.savefig(root/'rank_agreement.png',dpi=220);plt.close(fig)
m=pd.DataFrame(all_metrics);m.to_csv(root/'metrics.csv',index=False);print(m.to_string(index=False));fig,axes=plt.subplots(1,3,figsize=(11,4));
for ax,(metric,subset) in zip(axes,m.groupby('metric',sort=False)):
    if metric=='mse':subset=subset[subset.section=='all']
    ax.bar(subset.model,subset.value);ax.set_title(metric);ax.tick_params(axis='x',rotation=15)
fig.tight_layout();fig.savefig(root/'model_comparison.png',dpi=220);plt.close(fig)
