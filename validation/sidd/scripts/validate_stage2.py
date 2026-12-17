"""Verify saved count simulations and that every joint PCA used the modified expression."""
from pathlib import Path
import json
import sys

import anndata as ad
import nbformat
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from amici_batch_effects.simulation import (
    sha256_file, matrix_digest, count_layer, clean_targets, simulation_specs,
    make_simulation, validate_preservation,
)

OUT=ROOT/'results/batch_simulation'
DATA=ROOT/'data/processed/batch_simulation'
CFG=json.loads((ROOT/'configs/batch_simulation.json').read_text())
notebook=nbformat.read(ROOT/'notebooks/02_batch_simulation.ipynb',as_version=4)
nbformat.validate(notebook)
cells=[c for c in notebook.cells if c.cell_type=='code']
assert [c.execution_count for c in cells]==list(range(1,len(cells)+1))
assert not any(o.output_type=='error' for c in cells for o in c.outputs)
design=json.loads((OUT/'manifests/design.json').read_text())
assert design['configuration']==CFG
for path,expected in design['protected_stage1_files'].items():
    assert sha256_file(path)==expected,path
assert sha256_file(ROOT/'src/amici_batch_effects/simulation.py')==design['provenance']['simulator_sha256']
clean=ad.read_h5ad(ROOT/CFG['clean_dataset'])
assignment=pd.read_csv(OUT/'manifests/batch_assignment.csv',dtype={'cell_id':str})
indices=np.load(OUT/'umap/cohort_indices.npy',allow_pickle=False)
assert len(indices)==CFG['umap']['cohort_size'] and len(set(indices))==len(indices)
cohort=pd.read_csv(OUT/'umap/cohort.csv',dtype={'cell_id':str})
np.testing.assert_array_equal(cohort.cell_id,assignment.iloc[indices].cell_id)
original_counts=count_layer(clean)
targets=clean_targets(clean)
count_summary=pd.read_csv(OUT/'diagnostics/expression_summary.csv')
umap_summary=pd.read_csv(OUT/'umap/summary.csv')
specs=list(simulation_specs(CFG))
assert len(list(DATA.glob('*.h5ad')))==len(specs)
assert set(umap_summary.id)==set(s['id'] for s in specs)
checked_reproducibility=set()
identity_umap=None
per_type_summary=pd.read_csv(OUT/'umap/per_cell_type_summary.csv')
for spec in specs:
    path=DATA/f"{spec['id']}.h5ad"
    saved=json.loads((DATA/f"{spec['id']}.json").read_text())
    assert sha256_file(path)==saved['adata_sha256']
    assert saved['parameters']['provenance']==design['provenance']
    observed=ad.read_h5ad(path)
    validate_preservation(clean,observed,assignment,targets)
    assert matrix_digest(observed.X)==saved['diagnostics']['expression_sha256']
    assert matrix_digest(observed.layers['counts'])==saved['diagnostics']['count_matrix_sha256']
    parameters=json.loads(observed.uns['batch_simulation_parameters_json'])
    assert parameters==saved['parameters']
    if spec['method'] not in checked_reproducibility:
        repeated,_=make_simulation(clean,assignment,targets,spec['method'],spec['strength'],spec['seed'],design['provenance'])
        assert matrix_digest(repeated.X)==matrix_digest(observed.X)
        assert matrix_digest(repeated.layers['counts'])==matrix_digest(observed.layers['counts'])
        checked_reproducibility.add(spec['method'])
    b=assignment.technical_batch.to_numpy()=='B'
    totals=np.asarray(observed.layers['counts'].sum(1)).ravel()
    originals=np.asarray(original_counts.sum(1)).ravel()
    row=count_summary[(count_summary.id==spec['id'])&(count_summary.batch=='B')].iloc[0]
    np.testing.assert_allclose(row.total_count_ratio,totals[b].sum()/originals[b].sum())
    expected=saved['parameters']['moments']['expected_B_total']
    variance=saved['parameters']['moments']['conditional_B_total_variance']
    assert abs(totals[b].sum()-expected)<=6*np.sqrt(variance)+1e-8
    cells_csv=pd.read_csv(OUT/'diagnostics'/f"{spec['id']}_cells.csv.gz",dtype={'cell_id':str})
    np.testing.assert_array_equal(cells_csv.cell_id,clean.obs_names)
    np.testing.assert_array_equal(cells_csv.library_size,totals)
    delta=observed.X-clean.X
    squared=np.asarray(delta.multiply(delta).sum(1)).ravel()
    np.testing.assert_allclose(cells_csv.normalized_expression_rmse,np.sqrt(squared/clean.n_vars),rtol=2e-6,atol=1e-9)
    folder=OUT/'umap'/spec['id']
    em=json.loads((folder/'embedding_manifest.json').read_text())
    assert em['adata_sha256']==saved['adata_sha256']
    assert em['cohort_sha256']==sha256_file(OUT/'umap/cohort.csv')
    assert em['visualization_implementation_sha256']==sha256_file(ROOT/'src/amici_batch_effects/visualization.py')
    assert em['joint_pca_sha256']==sha256_file(folder/'joint_pca.npz')
    assert em['coordinates_sha256']==sha256_file(folder/'coordinates.csv.gz')
    pca=np.load(folder/'joint_pca.npz',allow_pickle=False)
    np.testing.assert_array_equal(pca['cell_ids'],cohort.cell_id)
    joint=np.vstack([clean.X[indices].toarray(),observed.X[indices].toarray()])
    with threadpool_limits(limits=2):
        reconstructed=(joint-pca['mean'])@pca['components'].T
    np.testing.assert_allclose(pca['pcs'],reconstructed,rtol=2e-4,atol=2e-5)
    n=len(indices)
    assert em['clean_expression_cohort_sha256']==matrix_digest(clean.X[indices])
    assert em['distorted_expression_cohort_sha256']==matrix_digest(observed.X[indices])
    coordinates=pd.read_csv(folder/'coordinates.csv.gz',dtype={'cell_id':str})
    assert len(coordinates)==2*n and not coordinates.duplicated(['condition','cell_id']).any()
    for condition in ['clean','distorted']:
        subset=coordinates[coordinates.condition==condition]
        np.testing.assert_array_equal(subset.cell_id,cohort.cell_id)
        np.testing.assert_array_equal(subset.cell_type,cohort.cell_type)
        np.testing.assert_array_equal(subset.technical_batch,cohort.technical_batch)
    assert np.isfinite(coordinates[['UMAP1','UMAP2']]).all().all()
    paired=pd.read_csv(folder/'paired_diagnostics.csv.gz',dtype={'cell_id':str})
    np.testing.assert_array_equal(paired.cell_id,cohort.cell_id)
    distance=np.linalg.norm(pca['pcs'][n:]-pca['pcs'][:n],axis=1)
    np.testing.assert_allclose(paired.pca_pair_distance,distance,rtol=2e-6,atol=1e-8)
    expr_delta=observed.X[indices]-clean.X[indices]
    np.testing.assert_allclose(paired.expression_pair_distance,np.sqrt(np.asarray(expr_delta.multiply(expr_delta).sum(1)).ravel()),rtol=2e-6,atol=1e-8)
    if spec['method']=='no_distortion':
        current=coordinates[['UMAP1','UMAP2']].to_numpy()
        if identity_umap is None: identity_umap=current
        else: np.testing.assert_array_equal(identity_umap,current)
        np.testing.assert_allclose(paired.expression_neighbor_overlap,1)
        np.testing.assert_allclose(distance,0,atol=2e-6)
    else:
        assert em['clean_expression_cohort_sha256']!=em['distorted_expression_cohort_sha256']
        assert distance.max()>0
    for image in ['joint_umap','paired_displacement']:
        for suffix in ['png','svg']:
            assert (folder/f'{image}.{suffix}').stat().st_size>1000
    for (ct,label),values in paired.groupby(['cell_type','technical_batch']):
        record=per_type_summary[(per_type_summary.id==spec['id'])&(per_type_summary.cell_type==ct)&(per_type_summary.technical_batch==label)].iloc[0]
        assert record.cohort_cells==len(values)
        for metric in ['expression_neighbor_overlap','expression_clean_cell_type_agreement','expression_distorted_cell_type_agreement']:
            np.testing.assert_allclose(record[metric],values[metric].mean(),rtol=2e-6,atol=1e-8)
    for label in ['A','B']:
        values=paired[paired.technical_batch==label]
        stored=umap_summary[(umap_summary.id==spec['id'])&(umap_summary.batch==label)].iloc[0]
        for metric in ['expression_neighbor_overlap','pca_neighbor_overlap','expression_distorted_cell_type_agreement',
                       'pca_distorted_same_batch_fraction','umap_pair_distance_in_clean_knn_units']:
            np.testing.assert_allclose(stored[metric+'_mean'],values[metric].mean(),rtol=2e-6,atol=1e-8)
run_path=OUT/'manifests/run_manifest.json'
run=json.loads(run_path.read_text())
run['files'].pop('results/batch_simulation/logs/independent_validation.log',None)
for path,record in run['files'].items():
    assert sha256_file(ROOT/path)==record['sha256'],path
for source in ['notebooks/02_batch_simulation.ipynb','configs/batch_simulation.json',
               'src/amici_batch_effects/simulation.py','src/amici_batch_effects/visualization.py',
               'tests/test_batch_simulation.py','scripts/validate_stage2.py']:
    run.setdefault('source_sha256',{})[source]=sha256_file(ROOT/source)
run['independent_validation']={'datasets_verified':len(specs),'joint_embeddings_verified':len(specs),
 'full_data_reproducibility_methods':sorted(checked_reproducibility),
 'stage1_source_and_artifacts_unchanged':True,'pca_reconstructed_from_actual_modified_expression':True}
run_path.write_text(json.dumps(run,indent=2,allow_nan=False)+'\n')
print(f'PASS: {len(specs)} artifacts and {len(specs)} joint embeddings; all metadata, actual expression inputs, count laws and Stage 1 hashes verified.')
