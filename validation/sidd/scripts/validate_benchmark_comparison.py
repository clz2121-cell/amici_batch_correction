"""Independently audit the executed, same-condition-only Stage 5A comparison."""
from pathlib import Path
import json
import importlib.metadata
import amici
import shutil
import subprocess
import sys
import anndata as ad
import nbformat
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(2)
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from amici_batch_effects.simulation import sha256_file
from amici_batch_effects.benchmarks import gene_ranking
from amici.interpretation._counterfactual_attention_module import AMICICounterfactualAttentionModule
OUT=ROOT/'results/lognormal_sigma1/benchmark_comparison'
nbpath=ROOT/'notebooks/05_clean_vs_distorted_benchmarks.ipynb'
nb=nbformat.read(nbpath,as_version=4)
nbformat.validate(nb)
cells=[c for c in nb.cells if c.cell_type=='code']
assert [c.execution_count for c in cells]==list(range(1,len(cells)+1))
assert not any(o.output_type=='error' for c in cells for o in c.outputs)
# Explicitly inspect model/data mapping and forbid any training calls in this notebook.
code='\n'.join(c.source for c in cells)
assert '.train(' not in code and 'reference_model_expression' not in code
cfg=json.loads((OUT/'manifests/evaluation_config.json').read_text())
assert cfg['policies']['same_condition_only'] and not cfg['policies']['retraining']
assert cfg['models']['clean']['evaluation_dataset']=='data/raw/breast_cancer_42.h5ad'
assert cfg['models']['distorted']['evaluation_dataset']=='data/processed/batch_simulation/lognormal_1_seed4101.h5ad'
protected=json.loads((OUT/'manifests/protected_inputs.json').read_text())
for file,expected in protected.items(): assert sha256_file(ROOT/file)==expected,file
assert subprocess.check_output(['git','-C',str(ROOT/'external/amici'),'rev-parse','HEAD'],text=True).strip()==cfg['amici_commit']
assert not subprocess.check_output(['git','-C',str(ROOT/'external/amici'),'status','--porcelain'],text=True).strip()
installed=Path(amici.__file__).parent
for upstream in (ROOT/'external/amici/src/amici').rglob('*.py'):
    relative=upstream.relative_to(ROOT/'external/amici/src/amici')
    assert sha256_file(upstream)==sha256_file(installed/relative),relative
interactions=json.loads((ROOT/'results/clean_baseline/manifests/interactions.json').read_text())
splits=pd.read_csv(OUT/'manifests/splits.csv',dtype={'cell_id':str})
test_ids=splits.loc[splits.split=='test','cell_id'].to_numpy()
assignment=pd.read_csv(ROOT/'results/batch_simulation/manifests/batch_assignment.csv',dtype={'cell_id':str}).set_index('cell_id').technical_batch
metrics=pd.read_csv(OUT/'metrics/average_precision.csv')
assert len(metrics)==72 and not metrics.duplicated(['condition','task','scope','batch']).any()
source={}
for condition in ['clean','distorted']:
    directory=OUT/'predictions'/condition
    adata=ad.read_h5ad(ROOT/cfg['models'][condition]['evaluation_dataset'])
    indices=adata.obs_names.get_indexer(test_ids)
    attention=np.load(directory/'heldout_attention.npz',allow_pickle=False)
    np.testing.assert_array_equal(attention['cell_ids'],test_ids)
    nn=attention['neighbor_indices']
    assert nn.shape==(3455,50) and attention['weights'].shape==(3455,14,50)
    np.testing.assert_array_equal(attention['neighbor_ids'],adata.obs_names.to_numpy(dtype=str)[nn])
    assert (adata.obs.cell_type.to_numpy()[nn]!=adata.obs.cell_type.to_numpy()[indices,None]).all()
    distances=np.linalg.norm(adata.obsm['spatial'][nn]-adata.obsm['spatial'][indices,None],axis=-1)
    np.testing.assert_allclose(attention['neighbor_distances'],distances,atol=1e-10)
    flat=pd.DataFrame({'cell_idx':np.repeat(test_ids,50),'neighbor_idx':attention['neighbor_ids'].ravel(),'expected':attention['weights'].max(axis=1).ravel()})
    gene=pd.read_csv(directory/'gene_scores.csv')
    sender=pd.read_csv(directory/'sender_scores.csv.gz',dtype={'cell_idx':str,'neighbor_idx':str})
    receiver=pd.read_csv(directory/'receiver_scores.csv',dtype={'cell_idx':str})
    assert len(gene)==1500 and len(sender)==172750 and len(receiver)==3455
    check=sender.merge(flat,on=['cell_idx','neighbor_idx'],validate='one_to_one')
    np.testing.assert_allclose(check.score,check.expected,rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(receiver.set_index('cell_idx').loc[test_ids].score,attention['weights'].max(axis=(1,2)),rtol=1e-12)
    # Ground truth is independently derived from geometry/types and original subtype annotations.
    recv_idx=adata.obs_names.get_indexer(sender.cell_idx); send_idx=adata.obs_names.get_indexer(sender.neighbor_idx)
    d=np.linalg.norm(adata.obsm['spatial'][recv_idx]-adata.obsm['spatial'][send_idx],axis=1)
    expected=np.zeros(len(sender),dtype=bool)
    for rule in interactions.values():
        expected|=(adata.obs.cell_type.to_numpy()[recv_idx]==rule['receiver'])&(adata.obs.cell_type.to_numpy()[send_idx]==rule['sender'])&(d<=rule['length_scale'])
    np.testing.assert_array_equal(sender['class'].astype(bool),expected)
    expected=np.isin(adata.obs.subtype.to_numpy()[indices],[r['interaction_subtype'] for r in interactions.values()])
    np.testing.assert_array_equal(receiver.set_index('cell_idx').loc[test_ids,'class'].astype(bool),expected)
    batched=pd.read_csv(directory/'gene_scores_by_batch.csv')
    for name,rule in interactions.items():
        ablation=np.load(directory/f'{name}_heldout_gene_ablation.npz',allow_pickle=False)
        rows=adata.obs_names.get_indexer(ablation['cell_ids'])
        np.testing.assert_array_equal(ablation['observed'],adata.X[rows].toarray())
        np.testing.assert_array_equal(ablation['genes'],adata.var_names)
        assert set(ablation['cell_ids'])<=set(test_ids)
        for batch in ['all','A','B']:
            mask=np.ones(len(rows),dtype=bool) if batch=='all' else assignment.loc[ablation['cell_ids']].to_numpy()==batch
            score=gene_ranking(ablation['full_residual'][mask],ablation['ablated_residual'][mask],ablation['observed'][mask])
            table=gene.loc[gene.interaction==name] if batch=='all' else batched.loc[(batched.interaction==name)&(batched.batch==batch)]
            np.testing.assert_allclose(table.set_index('gene').loc[adata.var_names].score,score,rtol=1e-6,atol=1e-7)
    gt=pd.read_csv(OUT/'manifests/gene_labels.csv').set_index(['interaction','gene'])
    np.testing.assert_array_equal(gene.set_index(['interaction','gene'])['class'],gt.reindex(gene.set_index(['interaction','gene']).index)['class'])
    for task,table in [('gene',gene),('sender',sender),('receiver',receiver)]:
        source[condition,task]=table
        for _,r in metrics.loc[(metrics.condition==condition)&(metrics.task==task)].iterrows():
            subset=table if r.batch=='all' else batched.loc[batched.batch==r.batch] if task=='gene' else table.loc[table.batch==r.batch]
            if r.scope!='pooled': subset=subset.loc[subset.interaction==r.scope] if task=='gene' else subset.loc[subset.receiver==interactions[r.scope]['receiver']]
            assert len(subset)==r.n_candidates and subset['class'].sum()==r.n_positive
            np.testing.assert_allclose(subset['class'].mean(),r.prevalence,rtol=1e-12)
            curve=pd.read_csv(OUT/'metrics/pr'/f'{task}_{r.scope}_{r.batch}_{condition}.csv')
            if r.n_positive==0:
                assert np.isnan(r.average_precision) and curve.empty and r.status=='undefined_no_positive_labels'
            else:
                np.testing.assert_allclose(average_precision_score(subset['class'],subset.score),r.average_precision,rtol=1e-12)
                p,rec,t=precision_recall_curve(subset['class'],subset.score)
                np.testing.assert_allclose(curve.precision,p); np.testing.assert_allclose(curve.recall,rec)
                np.testing.assert_allclose(curve.threshold.iloc[:-1],t)
    pred=np.load(directory/'heldout_expression.npz',allow_pickle=False)
    np.testing.assert_array_equal(pred['observed'],adata.X[indices].toarray())
    np.testing.assert_array_equal(pred['cell_ids'],test_ids)
    em=pd.read_csv(OUT/'metrics/expression_mse.csv')
    for _,r in em.loc[em.condition==condition].iterrows():
        mask=np.ones(len(test_ids),dtype=bool) if r.batch=='all' else assignment.loc[test_ids].to_numpy()==r.batch
        mse=np.mean((pred['prediction'][mask].astype(float)-pred['observed'][mask].astype(float))**2)
        np.testing.assert_allclose(r.mse,mse,rtol=1e-12)
    # Recompute official analytical ranges, including the coverage filter, from saved source quantities.
    length=pd.read_csv(directory/'length_scales_all_heads.csv.gz')
    summary=pd.read_csv(OUT/'metrics/length_scale_comparison.csv')
    heads=pd.read_csv(OUT/'metrics/validation_head_selection.csv')
    # Full neighbor geometry was already verified in the executed notebook; reconstruct for official coverage filtering.
    AMICI=__import__('amici',fromlist=['AMICI']).AMICI
    AMICI.setup_anndata(adata,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
    for name,rule in interactions.items():
        raw=pd.read_csv(directory/f'{name}_counterfactual_attention.csv.gz')
        cf=AMICICounterfactualAttentionModule(_adata=adata,_counterfactual_attention_df=raw,_labels_key='cell_type')
        recalculated=cf._calculate_length_scales(list(range(14)),[rule['sender']],attention_threshold=.1,sample_threshold=.02)
        actual=length.loc[length.interaction==name]
        keys=['head_idx','sender_type','neighbor_idx']
        check=actual.merge(recalculated,on=keys,validate='one_to_one',suffixes=('_saved','_computed'))
        assert len(check)==len(actual)
        np.testing.assert_allclose(check.length_scale_saved,check.length_scale_computed,rtol=2e-6,atol=2e-5) # CSV reload promotes the original float32 source quantities to float64.
        hh=heads.loc[(heads.condition==condition)&(heads.interaction==name)].sort_values('validation_explained_variance',ascending=False)
        selected=int(hh.iloc[0]['head'])
        r=summary.loc[(summary.condition==condition)&(summary.interaction==name)].iloc[0]
        assert selected==r.selected_head
        vals=actual.loc[actual.head_idx==selected,'length_scale']
        np.testing.assert_allclose([vals.median(),vals.quantile(.25),vals.quantile(.75)],[r.median_length_scale,r.q25,r.q75])
        assert len(vals)==r.n_sender_cells
for task,keys in [('gene',['interaction','gene']),('sender',['cell_idx','neighbor_idx']),('receiver',['cell_idx'])]:
    a,b=source['clean',task].set_index(keys),source['distorted',task].set_index(keys)
    assert len(a)==len(b) and a.index.isin(b.index).all()
    np.testing.assert_array_equal(a['class'],b.reindex(a.index)['class'])
ranks=pd.read_csv(OUT/'metrics/positive_ranking_changes.csv')
for task,keys in [('gene',['interaction','gene']),('sender',['cell_idx','neighbor_idx']),('receiver',['cell_idx'])]:
    for scope in ['pooled',*interactions]:
        saved=pd.read_csv(OUT/'predictions'/f'{task}_{scope}_paired_rankings.csv.gz',dtype={'cell_idx':str,'neighbor_idx':str})
        for condition in ['clean','distorted']:
            table=source[condition,task]
            if scope!='pooled': table=table.loc[table.interaction==scope] if task=='gene' else table.loc[table.receiver==interactions[scope]['receiver']]
            table=table.set_index(keys).reindex(saved.set_index(keys).index).reset_index()
            np.testing.assert_allclose(saved[condition+'_score'],table.score)
            np.testing.assert_allclose(saved[condition+'_rank'],table.score.rank(ascending=False,method='average'))
            if task=='sender':
                np.testing.assert_allclose(saved[condition+'_within_receiver_rank'],table.groupby('cell_idx').score.rank(ascending=False,method='average'))
        np.testing.assert_allclose(saved.rank_change,saved.distorted_rank-saved.clean_rank)
        positives=saved.loc[saved['class']==1]
        r=ranks.loc[(ranks.task==task)&(ranks.scope==scope)].iloc[0]
        assert len(positives)==r.n_positive
        np.testing.assert_allclose(r.median_rank_change,positives.rank_change.median(),equal_nan=True)
recovery=pd.read_csv(OUT/'metrics/gene_recovery_top50.csv')
for condition in ['clean','distorted']:
    for name in interactions:
        gt=source[condition,'gene'].loc[source[condition,'gene'].interaction==name].sort_values('score',ascending=False,kind='stable').head(50)
        r=recovery.loc[(recovery.condition==condition)&(recovery.interaction==name)].iloc[0]
        assert r.true_genes==gt['class'].sum() and r.n_selected==50
old=pd.read_csv(ROOT/'results/clean_baseline/metrics/average_precision.csv')
check=old.merge(metrics.loc[(metrics.condition=='clean')&(metrics.batch=='all')],on=['task','scope'],suffixes=('_old','_new'))
np.testing.assert_allclose(check.average_precision_old,check.average_precision_new,rtol=1e-10,equal_nan=True)
comp=pd.read_csv(OUT/'metrics/ap_comparison.csv')
np.testing.assert_allclose(comp.delta_ap,comp.average_precision_distorted-comp.average_precision_clean,equal_nan=True)
for file in ['pooled_ap','pooled_precision_recall','per_interaction_precision_recall','per_interaction_ap','delta_ap','interaction_length_scales','expression_mse','batch_stratified_ap']:
    for ext in ['png','svg','pdf']: assert (OUT/'figures'/f'{file}.{ext}').stat().st_size>1000
# The result bundle contains its own executed notebook and versioned evaluation code.
shutil.copyfile(nbpath,OUT/nbpath.name)
for path in [ROOT/'src/amici_batch_effects/benchmarks.py',Path(__file__),ROOT/'tests/test_benchmark_comparison.py']:
    target=OUT/'manifests'/path.name
    shutil.copyfile(path,target)
manifest={'validation':'PASS: 72 AP/PR results, identical candidates/labels, cached predictions, 6 range summaries, immutable inputs and executed notebook verified',
          'upstream_commit':cfg['amici_commit'],'installed_source_matches_pin':True,'packages':{name:importlib.metadata.version(name) for name in ['amici-st','torch','scvi-tools','anndata','scikit-learn','pandas','numpy']},'requirements_lock_sha256':sha256_file(ROOT/'requirements.lock.txt'),'source_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in [nbpath,ROOT/'src/amici_batch_effects/benchmarks.py',Path(__file__),ROOT/'tests/test_benchmark_comparison.py']},
          'files':{str(p.relative_to(OUT)):{'sha256':sha256_file(p),'bytes':p.stat().st_size} for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json' and p.parent.name!='logs'}}
(OUT/'manifests/artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(manifest['validation'])
print(comp.loc[(comp.batch=='all')&(comp.scope=='pooled'),['task','average_precision_clean','average_precision_distorted','delta_ap']].to_string(index=False))
