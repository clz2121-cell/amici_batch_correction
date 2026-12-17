"""Verify comparison plots/diagnostics against frozen Stage 2 coordinates, without refitting or simulation."""
from pathlib import Path
import json
import sys

import nbformat
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from amici_batch_effects.simulation import sha256_file
from amici_batch_effects.comparisons import verify_frozen_inputs

BASE=ROOT/'results/batch_simulation/umap'
OUT=BASE/'comparisons'
snapshot=json.loads((OUT/'input_manifest.json').read_text())
verify_frozen_inputs(ROOT,snapshot)
notebook=nbformat.read(ROOT/'notebooks/02_batch_simulation.ipynb',4)
nbformat.validate(notebook)
code=[cell for cell in notebook.cells if cell.cell_type=='code']
assert [cell.execution_count for cell in code]==list(range(1,len(code)+1))
assert not any(output.output_type=='error' for cell in code for output in cell.outputs)
cohort=pd.read_csv(BASE/'cohort.csv',dtype={'cell_id':str})
conditions=pd.read_csv(OUT/'condition_summary.csv')
per_type=pd.read_csv(OUT/'per_cell_type_summary.csv')
index=pd.read_csv(ROOT/'results/batch_simulation/manifests/simulation_artifacts.csv')
assert len(conditions)==42 and set(conditions.id)==set(index.id)
assert len(per_type)==42*7*3
for _,spec in index.iterrows():
    identifier=spec.id
    folder=OUT/identifier
    source=BASE/identifier
    original=pd.read_csv(source/'coordinates.csv.gz',dtype={'cell_id':str})
    overlay=pd.read_csv(folder/'batch_B_overlay_points.csv.gz',dtype={'cell_id':str})
    n_b=int((cohort.technical_batch=='B').sum())
    assert len(overlay)==2*n_b and set(overlay.technical_batch)=={'B'}
    assert not overlay.duplicated(['condition','cell_id']).any()
    for label in ['clean','distorted']:
        expected=original[(original.condition==label)&(original.technical_batch=='B')].set_index('cell_id')
        actual=overlay[overlay.condition==label].set_index('cell_id').loc[expected.index]
        assert len(actual)==n_b and set(actual.index)==set(expected.index)
        np.testing.assert_allclose(actual[['UMAP1','UMAP2']],expected[['UMAP1','UMAP2']],rtol=1e-12,atol=1e-12)
    distorted=original[original.condition=='distorted']
    assert len(distorted)==len(cohort) and distorted.cell_id.is_unique
    manifest=json.loads((folder/'source_manifest.json').read_text())
    assert manifest['plots']['overlay_B_pairs']==n_b
    assert manifest['plots']['distorted_unique_cells']==len(cohort)
    assert manifest['fit_performed'] is False
    assert manifest['source_coordinates_sha256']==sha256_file(source/'coordinates.csv.gz')
    assert manifest['source_pca_sha256']==sha256_file(source/'joint_pca.npz')
    pca=np.load(source/'joint_pca.npz',allow_pickle=False)
    np.testing.assert_array_equal(pca['cell_ids'],cohort.cell_id)
    n=len(cohort)
    pcs_before,pcs_after=pca['pcs'][:n],pca['pcs'][n:]
    actual=pd.read_csv(folder/'within_cell_type_diagnostics.csv.gz',dtype={'cell_id':str})
    np.testing.assert_array_equal(actual.cell_id,cohort.cell_id)
    previous=pd.read_csv(source/'paired_diagnostics.csv.gz',dtype={'cell_id':str}).set_index('cell_id').loc[cohort.cell_id]
    np.testing.assert_allclose(actual.expression_neighbor_overlap,previous.expression_neighbor_overlap,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(actual.expression_distorted_cell_type_agreement,previous.expression_distorted_cell_type_agreement,rtol=1e-12,atol=1e-12)
    silhouettes=pd.read_csv(source/'batch_silhouette_by_cell_type.csv').set_index('cell_type')
    for ct in sorted(set(cohort.cell_type)):
        ids=np.flatnonzero(cohort.cell_type.to_numpy()==ct)
        batch=cohort.technical_batch.to_numpy()[ids]
        k=min(15,len(ids)-1)
        expected_fraction=np.array([(np.sum(batch==b)-1)/(len(ids)-1) for b in batch])
        np.testing.assert_allclose(actual.loc[ids,'expected_same_batch_fraction'],expected_fraction)
        graphs=[]
        for name,values in [('clean',pcs_before),('distorted',pcs_after)]:
            x=values[ids]
            with threadpool_limits(limits=2):
                model=NearestNeighbors(n_neighbors=k+1,algorithm='brute',metric='euclidean',n_jobs=1).fit(x)
                candidates=model.kneighbors(x,return_distance=False)
            neighbors=np.vstack([row[row!=i][:k] for i,row in enumerate(candidates)])
            assert not (neighbors==np.arange(len(ids))[:,None]).any()
            same=(batch[neighbors]==batch[:,None]).sum(1)
            np.testing.assert_array_equal(actual.loc[ids,f'{name}_same_batch_neighbor_count'],same)
            np.testing.assert_allclose(actual.loc[ids,f'{name}_same_batch_fraction'],same/k)
            np.testing.assert_allclose(actual.loc[ids,f'{name}_batch_enrichment'],same/k/expected_fraction)
            graphs.append(neighbors)
        overlap=np.array([len(set(a)&set(b))/k for a,b in zip(*graphs)])
        np.testing.assert_allclose(actual.loc[ids,'within_type_pca_neighbor_preservation'],overlap)
        for query in ['all','A','B']:
            selected=actual.iloc[ids]
            if query!='all': selected=selected[selected.technical_batch==query]
            record=per_type[(per_type.id==identifier)&(per_type.cell_type==ct)&(per_type.query_batch==query)].iloc[0]
            assert record.cells==len(selected)
            for metric in ['distorted_batch_enrichment','expression_neighbor_overlap','expression_distorted_cell_type_agreement']:
                np.testing.assert_allclose(record[metric],selected[metric].mean(),rtol=2e-6,atol=1e-8)
            np.testing.assert_allclose(record.distorted_batch_silhouette,silhouettes.loc[ct,'distorted_batch_silhouette'])
    stored=conditions[conditions.id==identifier].iloc[0]
    np.testing.assert_allclose(stored.within_type_batch_enrichment,actual.distorted_batch_enrichment.mean())
    b=actual[actual.technical_batch=='B']
    np.testing.assert_allclose(stored.expression_neighbor_preservation_B,b.expression_neighbor_overlap.mean())
    np.testing.assert_allclose(stored.cell_type_agreement_B,b.expression_distorted_cell_type_agreement.mean())
    if spec.method=='no_distortion':
        np.testing.assert_allclose(actual.within_type_pca_neighbor_preservation,1)
        np.testing.assert_allclose(actual.batch_enrichment_change_from_clean,0)
    for name in ['batch_B_clean_vs_distorted','distorted_technical_batches','cell_type_technical_batches']:
        for suffix in ['png','svg']:
            assert (folder/f'{name}.{suffix}').stat().st_size>1000

for file,table,keys,metrics in [
    ('condition_control_contrasts.csv',conditions,['seed'],['within_type_batch_enrichment','within_type_batch_silhouette','expression_neighbor_preservation_B','cell_type_agreement_B']),
    ('per_cell_type_control_contrasts.csv',per_type,['seed','cell_type','query_batch'],['distorted_batch_enrichment','distorted_batch_silhouette','expression_neighbor_overlap'])]:
    contrast=pd.read_csv(OUT/file)
    assert len(contrast)==2*len(table)
    for control in ['no_distortion','stochastic_resampling']:
        reference=table[table.method==control].set_index(keys)
        selected=contrast[contrast.control==control]
        for _,row in selected.iterrows():
            key=tuple(row[k] for k in keys) if len(keys)>1 else row[keys[0]]
            for metric in metrics:
                np.testing.assert_allclose(row[metric+'_difference'],row[metric]-reference.loc[key,metric],rtol=2e-6,atol=1e-10)
manifest_path=OUT/'comparison_manifest.json'
manifest=json.loads(manifest_path.read_text())
for name,record in manifest['files'].items():
    assert sha256_file(OUT/name)==record['sha256'],name
for name in ['condition_comparison','focused_cell_type_comparison','methods_overlay','lognormal_strength_overlay']:
    assert (OUT/f'{name}.png').stat().st_size>1000
verify_frozen_inputs(ROOT,snapshot)
manifest['independent_validation']={'conditions':42,'matched_B_pairs_per_condition':n_b,
    'distorted_unique_cells_per_condition':len(cohort),'datasets_and_embeddings_unchanged':True,
    'within_type_neighbor_graphs_recomputed':True,'both_negative_controls_verified':True}
manifest['notebook_sha256']=sha256_file(ROOT/'notebooks/02_batch_simulation.ipynb')
manifest['validation_source_sha256']=sha256_file(Path(__file__))
manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
# Finalize the parent index after validating this extension's own mutable manifest.
parent_path=ROOT/'results/batch_simulation/manifests/run_manifest.json'
parent=json.loads(parent_path.read_text())
parent['files'].pop('results/batch_simulation/umap/comparisons/comparison_manifest.json',None)
parent['files'].pop('results/batch_simulation/umap/comparisons/validation.log',None)
for name in ['notebooks/02_batch_simulation.ipynb','src/amici_batch_effects/comparisons.py',
             'tests/test_batch_comparisons.py','scripts/validate_batch_comparisons.py']:
    parent.setdefault('source_sha256',{})[name]=sha256_file(ROOT/name)
parent['additional_comparison_validation']=manifest['independent_validation']
parent_path.write_text(json.dumps(parent,indent=2,allow_nan=False)+'\n')
print(f'PASS: 42 B-only overlays, 42 unique-cell distorted views, all seven cell-type panels, within-type enrichment, controls, and frozen input hashes.')
