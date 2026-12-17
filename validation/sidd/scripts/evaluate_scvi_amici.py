#!/usr/bin/env python3
"""Evaluate already-trained AMICI checkpoints; no retraining.

Sender AP uses geometric neighbor labels on held-out receivers, not GITIII filtering.
Run from the repository root: python -u scripts/12_evaluate_existing.py
"""
from pathlib import Path
import sys, json, argparse
import numpy as np
import pandas as pd
import anndata as ad
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'external/amici/benchmarks'), str(ROOT/'scripts')]
from amici import AMICI
from amici_benchmark_utils import (get_amici_gene_task_scores,
    get_amici_neighbor_interaction_scores, get_amici_receiver_subtype_scores)
from benchmark_utils import get_receiver_gt_ranked_genes, get_interaction_gt_neighbor_classes
from sigma_amici_sweep import BASE, clean_run_dir, selected_heads

parser=argparse.ArgumentParser()
parser.add_argument('--mode',choices=['existing','thinning','scvi'],default='scvi')
parser.add_argument('--seeds',type=int,nargs='+',default=[21,42,99])
parser.add_argument('--sim-seed',type=int,default=42)
parser.add_argument('--retention',type=float,default=.75)
parser.add_argument('--strength',type=float,default=1.0)
args=parser.parse_args()
RATE=str(args.retention).replace('.','p')
OUT = (ROOT/'results/scvi_latent_batch_induction'/'interaction_recovery'/f'z1_strength{str(args.strength).replace(".","p")}_seed{args.sim_seed}' if args.mode=='scvi'
       else ROOT/'results/interaction_recovery_existing' if args.mode=='existing'
       else ROOT/f'results/count_thinning/interaction_recovery/retain{RATE}_sim{args.sim_seed}')
OUT.mkdir(parents=True,exist_ok=True)
clean = ad.read_h5ad(ROOT/'data/raw/breast_cancer_42.h5ad')
rules = json.loads((BASE/'manifests/interactions.json').read_text())
SEEDS=args.seeds
PLOT_SEED=42 if 42 in SEEDS else SEEDS[0]
CONDITIONS=(['clean','scvi_z1'] if args.mode=='scvi'
            else ['clean','gene_global','celltype_gene'] if args.mode=='existing'
            else ['clean','thinning_uniform','thinning_gene','thinning_celltype_gene'])
TEST=set(clean.obs_names[clean.obs.train_test_split.astype(str)=='test'].astype(str))
assert len(TEST)==3455

if args.mode == 'scvi':
    z_tag = str(args.strength).replace('.', 'p')
    latent_name = f'latent_z1_strength{z_tag}_seed{args.sim_seed}'
    latent_data = ROOT / f'results/scvi_latent_batch_induction/seed_{args.sim_seed}/datasets/{latent_name}.h5ad'
    sample_dist = ad.read_h5ad(latent_data)
else:
    sample_dist=ad.read_h5ad(ROOT/'results/celltype_global_comparison/datasets/gene_global_sigma1p0_sim42.h5ad')
assert (sample_dist.obs_names==clean.obs_names).all()
BATCH=pd.Series(sample_dist.obs.technical_batch.astype(str).to_numpy(),index=clean.obs_names.astype(str))
del sample_dist

AMICI.setup_anndata(clean,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
gt_edges=get_interaction_gt_neighbor_classes(clean,rules,'cell_type')
for c in ['cell_idx','neighbor_idx']:gt_edges[c]=gt_edges[c].astype(str)
gt_edges=gt_edges[gt_edges.cell_idx.isin(TEST)].copy()
assert len(gt_edges)==3455*50
ct_map=pd.Series(clean.obs.cell_type.astype(str).to_numpy(),index=clean.obs_names.astype(str))
st_map=pd.Series(clean.obs.subtype.astype(str).to_numpy(),index=clean.obs_names.astype(str))
gt_edges['receiver_type']=gt_edges.cell_idx.map(ct_map)

# Always construct gene labels on the original CLEAN dataset.
gene_gt={}
for name,r in rules.items():
    g=get_receiver_gt_ranked_genes(clean,r['receiver'],r['interaction_subtype'],r['neutral_subtype'],'subtype')
    gene_gt[name]=g[['gene','class']].assign(gene=g.gene.astype(str))
    print('Gene positives',name,int(g['class'].sum()),flush=True)

def average_prec(y,s):
    y=np.asarray(y,dtype=int)
    return float(average_precision_score(y,s)) if y.sum()>0 else float('nan')

def store_ap(rows,kind,seed,task,scope,data):
    rows.append({'kind':kind,'train_seed':seed,'task':task,'scope':scope,
                 'n':len(data),'positives':int(data['class'].sum()),
                 'AP':average_prec(data['class'],data['amici_scores'])})

def neighbors(model,adata):
    edges=get_amici_neighbor_interaction_scores(model,adata)
    edges[['cell_idx','neighbor_idx']]=edges[['cell_idx','neighbor_idx']].astype(str)
    edges=edges.loc[edges.cell_idx.isin(TEST),['cell_idx','neighbor_idx','amici_scores']].copy()
    assert not edges.duplicated(['cell_idx','neighbor_idx']).any()
    return edges

def load_model(path,adata):
    AMICI.setup_anndata(adata,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
    model=AMICI.load(str(path),adata=adata)
    model.module.eval()
    return model

def compare_edges(a,b,condition,seed,context):
    d=a.merge(b,on=['cell_idx','neighbor_idx'],suffixes=('_clean','_other'),validate='one_to_one')
    assert len(d)==len(a)==len(b)
    rows=[]
    for cell,group in d.groupby('cell_idx',sort=False):
        ids=group.neighbor_idx.to_numpy(str)
        x=group.amici_scores_clean.to_numpy(float)
        y=group.amici_scores_other.to_numpy(float)
        A=set(ids[np.lexsort((ids,-x))[:5]])
        B=set(ids[np.lexsort((ids,-y))[:5]])
        corr=spearmanr(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
        rows.append({'kind':condition,'train_seed':seed,'comparison':context,'cell_idx':cell,
                     'technical_batch':BATCH.loc[cell], 'neighbor_spearman':corr,
                     'neighbor_top5_jaccard':len(A&B)/len(A|B),
                     'mean_abs_attention_change':float(np.mean(np.abs(x-y)))})
    return rows

ap_rows=[]; overlap_rows=[]; att_rows=[]; mse_rows=[]
plot_inputs={}
for seed in SEEDS:
    models={}; data={}; edges={}; gene_tables={}
    print('\n===== TRAINING SEED',seed,'=====',flush=True)
    for kind in CONDITIONS:
        if kind=='clean':
            path=ROOT/'data/raw/breast_cancer_42.h5ad'
            checkpoint=(ROOT/f'results/scvi_latent_batch_induction/amici_results/clean_matched/train_seed_{seed}/model'
                        if args.mode=='scvi' else clean_run_dir(selected_heads(),seed)/'model')
        elif args.mode=='scvi':
            path=latent_data
            checkpoint=ROOT/f'results/scvi_latent_batch_induction/amici_results/{latent_name}/train_seed_{seed}/model'
        elif args.mode=='existing':
            path=ROOT/f'results/celltype_global_comparison/datasets/{kind}_sigma1p0_sim42.h5ad'
            checkpoint=ROOT/f'results/celltype_global_comparison/amici_results/{kind}_sigma1p0_sim42/train_seed_{seed}/model'
        else:
            condition=f'{kind}_retain{RATE}_sim{args.sim_seed}'
            path=ROOT/f'results/count_thinning/datasets/{condition}.h5ad'
            checkpoint=ROOT/f'results/count_thinning/amici_results/{condition}/train_seed_{seed}/model' 
        assert path.exists(),path
        assert (checkpoint/'model.pt').exists(),checkpoint
        data[kind]=clean if kind=='clean' else ad.read_h5ad(path)
        np.testing.assert_array_equal(data[kind].obs_names,clean.obs_names)
        np.testing.assert_array_equal(data[kind].obsm['spatial'],clean.obsm['spatial'])
        model=load_model(checkpoint,data[kind])
        models[kind]=checkpoint
        print('Scoring',kind,flush=True)
        # Same CLEAN target for every model makes expression MSE comparable.
        test_positions=np.flatnonzero(clean.obs_names.astype(str).isin(TEST))
        pred_expr=model.get_predictions(data[kind],indices=test_positions,
                                        batch_size=128,prog_bar=False)
        target_clean=clean.X[test_positions].toarray()
        target_observed=data[kind].X[test_positions].toarray()
        test_batches=BATCH.loc[clean.obs_names[test_positions].astype(str)].to_numpy()
        for part in ['all','A','B']:
            choose=np.ones(len(test_positions),dtype=bool) if part=='all' else test_batches==part
            mse_rows.append({'kind':kind,'train_seed':seed,'batch':part,
                'n_test_receivers':int(choose.sum()),
                'MSE_to_clean_target':float(np.mean((pred_expr[choose]-target_clean[choose])**2)),
                'MSE_to_observed_target':float(np.mean((pred_expr[choose]-target_observed[choose])**2))})
        del pred_expr,target_clean,target_observed
        edges[kind]=neighbors(model,data[kind])
        # Geometric positive sender pairs, pooled and per receiver type.
        scored=gt_edges.merge(edges[kind],on=['cell_idx','neighbor_idx'],validate='one_to_one')
        store_ap(ap_rows,kind,seed,'sender_geometric','pooled',scored)
        for interaction,rule in rules.items():
            d=scored[scored.receiver_type==rule['receiver']]
            store_ap(ap_rows,kind,seed,'sender_geometric',interaction,d)
        # Receiver positive-vs-neutral subtype AP, separately for each planted interaction.
        receiver=get_amici_receiver_subtype_scores(model,data[kind])
        receiver['cell_idx']=receiver.cell_idx.astype(str)
        receiver=receiver[receiver.cell_idx.isin(TEST)].copy()
        receiver['cell_type']=receiver.cell_idx.map(ct_map)
        receiver['subtype']=receiver.cell_idx.map(st_map)
        receiver['class']=receiver.subtype.isin(
            [r['interaction_subtype'] for r in rules.values()]
        ).astype(int)
        store_ap(ap_rows,kind,seed,'receiver_pooled_test','pooled',receiver)
        for interaction,rule in rules.items():
            d=receiver[(receiver.cell_type==rule['receiver']) &
                       receiver.subtype.isin([rule['neutral_subtype'],rule['interaction_subtype']])].copy()
            d['class']=(d.subtype==rule['interaction_subtype']).astype(int)
            store_ap(ap_rows,kind,seed,'receiver_subtype',interaction,d)
        # Official full-dataset neighbor ablation gene scores, but *clean* ground truth.
        gene=[]
        for interaction,rule in rules.items():
            predicted=get_amici_gene_task_scores(model,data[kind],rule['sender'],rule['receiver'])
            predicted=predicted[predicted.sender.astype(str)==rule['sender']]
            d=gene_gt[interaction].merge(predicted[['gene','amici_scores']],on='gene',validate='one_to_one')
            d['interaction']=interaction
            store_ap(ap_rows,kind,seed,'gene',interaction,d)
            gene.append(d)
        gene_tables[kind]=pd.concat(gene,ignore_index=True)
        store_ap(ap_rows,kind,seed,'gene','pooled',gene_tables[kind])
        gene_tables[kind].to_csv(OUT/f'genes_{kind}_seed{seed}.csv',index=False)
        edges[kind].to_csv(OUT/f'edges_{kind}_seed{seed}.csv.gz',index=False)
        del model
    # Compare matched, identical receiver-neighbor pairs and same train seeds.
    for kind in CONDITIONS[1:]:
        att_rows += compare_edges(edges['clean'],edges[kind],kind,seed,'combined_own_input')
        # Distorted checkpoint evaluated on identical clean input (model-side difference).
        m=load_model(models[kind],clean)
        fixed=neighbors(m,clean)
        att_rows += compare_edges(edges['clean'],fixed,kind,seed,'fixed_clean_input')
        del m
        # Clean checkpoint evaluated on distorted expression (fixed learned weights).
        m=load_model(models['clean'],data[kind])
        exposed=neighbors(m,data[kind])
        att_rows += compare_edges(edges['clean'],exposed,kind,seed,'clean_model_distorted_input')
        del m
        for interaction in rules:
            a=gene_tables['clean'][gene_tables['clean'].interaction==interaction]
            b=gene_tables[kind][gene_tables[kind].interaction==interaction]
            a=a.sort_values(['amici_scores','gene'],ascending=[False,True])
            b=b.sort_values(['amici_scores','gene'],ascending=[False,True])
            top_a=set(a.head(50).gene.astype(str));top_b=set(b.head(50).gene.astype(str))
            positives=set(a[a['class']==1].gene.astype(str))
            aligned=a[['gene','amici_scores']].merge(b[['gene','amici_scores']],on='gene',
                    suffixes=('_clean','_dist'),validate='one_to_one')
            overlap_rows.append({'kind':kind,'train_seed':seed,'interaction':interaction,
                'n_positive':len(positives),'top50_shared':len(top_a&top_b),
                'top50_jaccard':len(top_a&top_b)/len(top_a|top_b),
                'clean_TP_at50':len(top_a&positives),'distorted_TP_at50':len(top_b&positives),
                'lost_top50_genes':';'.join(sorted(top_a-top_b)),
                'new_top50_genes':';'.join(sorted(top_b-top_a)),
                'gene_score_spearman':spearmanr(aligned.amici_scores_clean,aligned.amici_scores_dist).statistic})
    if seed==PLOT_SEED:plot_inputs={k:edges[k].copy() for k in CONDITIONS}
    del models,data,edges,gene_tables

pd.DataFrame(ap_rows).to_csv(OUT/'recovery_AP_all.csv',index=False)
pd.DataFrame(mse_rows).to_csv(OUT/'expression_MSE.csv',index=False)
pd.DataFrame(overlap_rows).to_csv(OUT/'top50_overlap.csv',index=False)
stability=pd.DataFrame(att_rows)
stability.to_csv(OUT/'attention_per_receiver.csv.gz',index=False,compression='gzip')
stability.groupby(['kind','train_seed','comparison','technical_batch'],as_index=False).agg(
    mean_spearman=('neighbor_spearman','mean'),
    mean_top5_jaccard=('neighbor_top5_jaccard','mean'),
    mean_abs_attention_change=('mean_abs_attention_change','mean'),
    n_receivers=('cell_idx','nunique'),
).to_csv(OUT/'attention_summary.csv',index=False)

# Spatial maps: attention received by each target receiver from its intended sender type.
spatial=np.asarray(clean.obsm['spatial'])[:,:2]
for interaction,rule in rules.items():
    recipient_type=rule['receiver']; sender_type=rule['sender']
    subset=(clean.obs.cell_type.astype(str).to_numpy()==recipient_type) & \
           clean.obs_names.astype(str).isin(TEST)
    ids=clean.obs_names[subset].astype(str)
    xy=spatial[subset]
    vals=[]
    for kind in CONDITIONS:
        e=plot_inputs[kind]
        e=e[e.neighbor_idx.map(ct_map)==sender_type]
        scores=e.groupby('cell_idx').amici_scores.max().reindex(ids).to_numpy(float)
        vals.append(scores)
    valid=np.concatenate([v[np.isfinite(v)] for v in vals])
    vmax=max(float(np.percentile(valid,99)),1e-6) if len(valid) else 1.0
    fig,axes=plt.subplots(1,len(CONDITIONS),figsize=(5*len(CONDITIONS),4.5),sharex=True,sharey=True,constrained_layout=True)
    for ax,kind,values in zip(axes,CONDITIONS,vals):
        ax.scatter(spatial[:,0],spatial[:,1],s=.2,alpha=.10,c='gray',rasterized=True)
        mask=np.isfinite(values)
        im=ax.scatter(xy[mask,0],xy[mask,1],c=values[mask],s=8,vmin=0,vmax=vmax,rasterized=True)
        ax.set_title(kind);ax.set_aspect('equal')
        ax.set_xticks([]);ax.set_yticks([])
    axes[0].invert_yaxis()
    fig.colorbar(im,ax=axes,label='Max attention to sender-type neighbor',shrink=.75)
    fig.savefig(OUT/f'spatial_attention_{interaction}.png',dpi=170)
    plt.close(fig)

print('\n=== AVERAGE AP BY THREE TRAINING SEEDS ===')
print(pd.DataFrame(ap_rows).groupby(['task','scope','kind'])['AP'].mean().round(4).to_string())
print('\nOutputs:',OUT)
