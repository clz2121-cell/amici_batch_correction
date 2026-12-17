"""Verify actual model-derived sources and every Stage 5B analysis family."""
from pathlib import Path
import json
import sys
import shutil
import subprocess
import importlib.metadata
import nbformat
import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from amici import AMICI
import amici
from amici.interpretation import AMICIAblationModule
from amici_batch_effects.simulation import sha256_file
from amici_batch_effects.interaction_analysis import ablation_statistics,overlap_summary,top_indices,select_region

torch.set_num_threads(2)
OUT=ROOT/'results/lognormal_sigma1/interaction_analysis'
BASE=ROOT/'results/lognormal_sigma1/benchmark_comparison'
nbpath=ROOT/'notebooks/06_interaction_interpretation.ipynb'
notebook=nbformat.read(nbpath,as_version=4);nbformat.validate(notebook)
cells=[c for c in notebook.cells if c.cell_type=='code']
assert [c.execution_count for c in cells]==list(range(1,len(cells)+1))
assert not any(o.output_type=='error' for c in cells for o in c.outputs)
code='\n'.join(c.source for c in cells)
assert '.train(' not in code and 'reference_model_expression' not in code
config=json.loads((OUT/'manifests/analysis_config.json').read_text())
for path,expected in json.loads((OUT/'manifests/protected_inputs.json').read_text()).items():assert sha256_file(ROOT/path)==expected,path
assert subprocess.check_output(['git','-C',str(ROOT/'external/amici'),'rev-parse','HEAD'],text=True).strip()==config['upstream_commit']
assert not subprocess.check_output(['git','-C',str(ROOT/'external/amici'),'status','--porcelain'],text=True).strip()
for file in (ROOT/'external/amici/src/amici').rglob('*.py'):
    relative=file.relative_to(ROOT/'external/amici/src/amici')
    assert sha256_file(file)==sha256_file(Path(amici.__file__).parent/relative),relative
assert config['carly_pdf_available']
assert sha256_file(OUT/'manifests/carly_reference.pdf')==config['reference_pdf_sha256']
assert json.loads((OUT/'manifests/reference_pdf.json').read_text())['pages']==6
assert config['models']['clean']['evaluation_dataset']=='data/raw/breast_cancer_42.h5ad'
assert config['models']['distorted']['evaluation_dataset']=='data/processed/batch_simulation/lognormal_1_seed4101.h5ad'
splits=pd.read_csv(BASE/'manifests/splits.csv',dtype={'cell_id':str});test_ids=splits.loc[splits.split=='test','cell_id'].to_numpy()
interactions=json.loads((ROOT/'results/clean_baseline/manifests/interactions.json').read_text())
stats=pd.read_csv(OUT/'03_neighbor_genes/source_data/all_gene_contributions.csv.gz')
head_stats=pd.read_csv(OUT/'05_head_genes/source_data/head_gene_contributions.csv.gz')
selected_heads=pd.read_csv(OUT/'05_head_genes/source_data/selected_local_heads.csv')
selection=pd.read_csv(BASE/'metrics/validation_head_selection.csv')
assert len(stats)==2*42*500 and not stats.duplicated(['condition','receiver','sender','gene']).any()
assert len(selected_heads)==12
for condition,record in config['models'].items():
    adata=ad.read_h5ad(ROOT/record['evaluation_dataset']);idx=adata.obs_names.get_indexer(test_ids)
    ct=adata.obs.cell_type.to_numpy()
    dataset_sha=sha256_file(ROOT/record['evaluation_dataset'])
    cached=np.load(BASE/'predictions'/condition/'heldout_expression.npz',allow_pickle=False)
    for file in sorted((OUT/'source_predictions/ablation').glob(condition+'_*.npz')):
        meta=json.loads(file.with_suffix('.json').read_text())
        assert meta['sha256']==sha256_file(file) and meta['request']['model_sha256']==record['sha256']
        assert meta['request']['dataset_sha256']==dataset_sha
        assert meta['request']['helper_sha256']==sha256_file(ROOT/'src/amici_batch_effects/interaction_analysis.py')
        raw=np.load(file,allow_pickle=False)
        positions=adata.obs_names.get_indexer(raw['cell_ids']);subset=adata.obs_names[idx].get_indexer(raw['cell_ids'])
        assert (subset>=0).all()
        np.testing.assert_array_equal(raw['observed'],adata.X[positions].toarray())
        np.testing.assert_allclose(raw['full_residual']+raw['observed'],cached['prediction'][subset],rtol=3e-5,atol=3e-7)
        receiver=meta['request']['receiver']
        for j,sender in enumerate(raw['senders']):
            computed=ablation_statistics(raw['full_residual'],raw['ablated_residual'][j],raw['observed'])
            saved=stats.loc[(stats.condition==condition)&(stats.receiver==receiver)&(stats.sender==sender)].set_index('gene').loc[adata.var_names]
            for column in computed:np.testing.assert_allclose(saved[column],computed[column],rtol=2e-6,atol=1e-7)
            for name,rule in interactions.items():
                if receiver==rule['receiver'] and sender==rule['sender']:
                    old=np.load(BASE/'predictions'/condition/f'{name}_heldout_gene_ablation.npz',allow_pickle=False)
                    np.testing.assert_array_equal(raw['cell_ids'],old['cell_ids'])
                    np.testing.assert_allclose(raw['ablated_residual'][j],old['ablated_residual'],rtol=3e-5,atol=3e-7)
    for _,r in selected_heads.loc[selected_heads.condition==condition].iterrows():
        ranking=selection.loc[(selection.condition==condition)&(selection.interaction==r.interaction)].sort_values(['validation_explained_variance','head'],ascending=[False,True])
        assert int(ranking.iloc[int(r.within_model_rank)-1]['head'])==r['head']
        file=OUT/'source_predictions/head_ablation'/f'{condition}_{r.interaction}_head{int(r["head"])}.npz'
        raw=np.load(file,allow_pickle=False);meta=json.loads(file.with_suffix('.json').read_text())
        assert meta['sha256']==sha256_file(file) and meta['request']['head']==int(r['head'])
        np.testing.assert_array_equal(raw['observed'],adata[raw['cell_ids']].X.toarray())
        for j,sender in enumerate(raw['senders']):
            computed=ablation_statistics(raw['full_residual'],raw['ablated_residual'][j],raw['observed'])
            saved=head_stats.loc[(head_stats.condition==condition)&(head_stats.interaction==r.interaction)&(head_stats['head']==r['head'])&(head_stats.sender==sender)].set_index('gene').loc[adata.var_names]
            for column in computed:np.testing.assert_allclose(saved[column],computed[column],rtol=2e-6,atol=1e-7)
    # Reload both checkpoints only on their own data. Verify a selected-head ablation from live inference.
    AMICI.setup_anndata(adata,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
    model=AMICI.load((ROOT/record['path']).parent,adata=adata,accelerator='cpu',device='auto');model.module.eval()
    head=int(selected_heads.loc[(selected_heads.condition==condition)&(selected_heads.interaction=='interaction_1')&(selected_heads.within_model_rank==1),'head'].iloc[0])
    raw=np.load(OUT/'source_predictions/head_ablation'/f'{condition}_interaction_1_head{head}.npz',allow_pickle=False)
    with torch.inference_mode():
        full,obs=AMICIAblationModule._get_ct_residuals_for_ablated_head(model,'DCIS',adata=adata,ablate_heads=True,head_idx=head)
        ablated,_=AMICIAblationModule._get_ct_residuals_for_ablated_head(model,'DCIS',adata=adata,ablate_heads=True,head_idx=head,ablated_neighbor_ct='Macrophages')
    receiver_ids=adata.obs_names[ct=='DCIS'];mask=receiver_ids.isin(test_ids)
    np.testing.assert_array_equal(raw['cell_ids'],receiver_ids[mask])
    np.testing.assert_allclose(raw['full_residual'],full.values[mask],rtol=3e-5,atol=3e-7)
    j=list(raw['senders']).index('Macrophages')
    np.testing.assert_allclose(raw['ablated_residual'][j],ablated.values[mask],rtol=3e-5,atol=3e-7)
    # Every binned curve is reconstructed directly from per-head model attention and geometry.
    file=OUT/'source_predictions'/f'{condition}_heldout_attention.npz'
    assert sha256_file(file)==sha256_file(BASE/'predictions'/condition/'heldout_attention.npz')
    attention=np.load(file,allow_pickle=False)
    binned=pd.read_csv(OUT/'06_attention_distance/source_data/binned_attention.csv.gz')
    for name,rule in interactions.items():
        mask=ct[idx]==rule['receiver'];w=attention['weights'][mask];d=attention['neighbor_distances'][mask];senders=ct[attention['neighbor_indices'][mask]]
        for _,r in binned.loc[(binned.condition==condition)&(binned.interaction==name)].iterrows():
            wh=w.mean(1) if r['head']==-1 else w[:,int(r['head']),:]
            bm=(senders==r.sender)&(d>=r.bin_left)&(d<r.bin_right)
            assert int(bm.sum())==r.n_edges and bool(r.plotted)==(r.n_edges>=5)
            np.testing.assert_allclose(r.mean_attention,wh[bm].mean() if bm.any() else np.nan,rtol=1e-11,atol=1e-14,equal_nan=True)
    del model,adata
# Network direction, count definition, thresholds and transitions.
network=pd.read_csv(OUT/'02_networks/source_data/network_changes.csv')
assert len(network)==42 and (network.sender!=network.receiver).all()
matrices={c:pd.read_csv(OUT/'01_weights/source_data'/f'{c}_weight_matrix.csv',index_col=0) for c in ['clean','distorted']}
threshold=np.quantile(matrices['clean'].to_numpy().ravel(),.86)
assert threshold==config['network']['shared_threshold']
for _,r in network.iterrows():
    for c in matrices:
        table=stats.loc[(stats.condition==c)&(stats.receiver==r.receiver)&(stats.sender==r.sender)]
        expected=((table.q<.05)&(table.contribution>0)).sum()
        assert matrices[c].loc[r.sender,r.receiver]==expected and r[c+'_weight']==expected
    assert r.delta==r.distorted_weight-r.clean_weight
    a,b=r.clean_weight>=threshold,r.distorted_weight>=threshold
    expected='retained' if a and b else 'disappeared' if a else 'appeared' if b else 'absent'
    assert r.display_transition==expected
stability=json.loads((OUT/'01_weights/source_data/rank_stability.json').read_text())
np.testing.assert_allclose(stability['off_diagonal_spearman'],spearmanr(network.clean_weight,network.distorted_weight).statistic)
# Fixed, label-based genes and head-independent range sources.
gt=pd.read_csv(BASE/'manifests/gene_labels.csv')
for name,panel in config['gene_panels'].items():
    if name!='interaction_3':
        expected=gt.loc[(gt.interaction==name)&(gt['class']==1)].sort_values('log_fold_change',ascending=False,kind='stable').gene.head(8).tolist()
        assert panel['genes']==expected
ranges=pd.read_csv(OUT/'04_length_scales/source_data/all_head_ranges.csv.gz')
for c in matrices:
    saved=pd.read_csv(BASE/'predictions'/c/'length_scales_all_heads.csv.gz')
    actual=ranges.loc[ranges.condition==c].drop(columns='condition').reset_index(drop=True)
    pd.testing.assert_frame_equal(saved,actual,check_dtype=False)
# Spatial candidates, GT/geometry-only region choice, top-K, rankings and displayed arrows.
adata=ad.read_h5ad(ROOT/config['models']['clean']['evaluation_dataset']);coords=adata.obsm['spatial']
regions=json.loads((OUT/'07_spatial_maps/source_data/region_selection.json').read_text())
spatial=pd.read_csv(OUT/'07_spatial_maps/source_data/topk_spatial_metrics.csv')
source_edges=pd.read_csv(BASE/'predictions/clean/sender_scores.csv.gz',dtype={'cell_idx':str,'neighbor_idx':str})
for name,rule in interactions.items():
    pair=source_edges.loc[(source_edges.receiver==rule['receiver'])&(source_edges.sender==rule['sender'])].reset_index(drop=True)
    recv=adata.obs_names.get_indexer(pair.cell_idx);send=adata.obs_names.get_indexer(pair.neighbor_idx)
    region,mask=select_region(pair,coords,recv,send,half_width=125.)
    assert region==regions[name]
    roi=pd.read_csv(OUT/'07_spatial_maps/source_data'/f'{name}_candidate_edges.csv',dtype={'cell_idx':str,'neighbor_idx':str})
    np.testing.assert_array_equal(roi[['cell_idx','neighbor_idx','class']],pair.loc[mask,['cell_idx','neighbor_idx','class']])
    for endpoint in ['sender','receiver']:
        xy=coords[roi[endpoint+'_full_index'].to_numpy()]
        np.testing.assert_allclose(roi[[endpoint+'_x',endpoint+'_y']],xy)
    for _,r in spatial.loc[spatial.interaction==name].iterrows():
        check=overlap_summary(roi.clean_score,roi.distorted_score,roi['class'],int(r.k))
        for col,value in check.items():np.testing.assert_allclose(r[col],value)
    chosen=pd.read_csv(OUT/'07_spatial_maps/source_data'/f'{name}_displayed_edges.csv',dtype={'cell_idx':str,'neighbor_idx':str})
    for c in matrices:
        expected=roi.iloc[top_indices(roi[c+'_score'],25)]
        actual=chosen.loc[chosen['selected_'+c]]
        assert set(zip(expected.cell_idx,expected.neighbor_idx))==set(zip(actual.cell_idx,actual.neighbor_idx))
assert len(list(OUT.glob('*/figures/*.png')))==17 and len(list(OUT.glob('*/figures/*.pdf')))==17
for file in OUT.glob('*/figures/*'):assert file.stat().st_size>1000,file
for name,expected in json.loads((OUT/'manifests/protected_inputs.json').read_text()).items():assert sha256_file(ROOT/name)==expected,name
shutil.copyfile(nbpath,OUT/nbpath.name)
source_paths=[ROOT/'src/amici_batch_effects/interaction_analysis.py',Path(__file__),ROOT/'tests/test_interaction_analysis.py']
for path in source_paths:shutil.copyfile(path,OUT/'manifests'/path.name)
manifest={'validation':'PASS: corresponding-condition ablations, live local-head predictions, network counts/directions, distance bins, range sources, fixed genes, GT-only regions, top-K metrics, executed notebook and immutable inputs.',
          'upstream_commit':config['upstream_commit'],'source_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in [nbpath,*source_paths]},
          'packages':{p:importlib.metadata.version(p) for p in ['amici-st','torch','numpy','pandas','scvi-tools','anndata']},
          'files':{str(p.relative_to(OUT)):{'sha256':sha256_file(p),'bytes':p.stat().st_size} for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json' and p.parent.name!='logs'}}
(OUT/'manifests/artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(manifest['validation'])
print('17 figure sets (PNG/PDF), 42 ordered cell-type pairs, 12 independently selected local heads.')
