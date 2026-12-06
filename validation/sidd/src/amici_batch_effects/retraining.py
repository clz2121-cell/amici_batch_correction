"""Validation and expression metrics for the fixed Stage 4 AMICI experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .simulation import clean_targets, count_layer, matrix_digest, normalize_counts, sha256_file, validate_preservation


def select_distorted_artifact(root, method='lognormal', strength=1., seed=4101):
    """Resolve one existing artifact through the Stage 2 index, never through a guessed filename."""
    root=Path(root)
    index=pd.read_csv(root/'results/batch_simulation/manifests/simulation_artifacts.csv')
    selected=index[(index.method==method)&(index.strength==strength)&(index.seed==seed)]
    if len(selected)!=1:
        raise ValueError(f'Expected one artifact, found {len(selected)} for {method}/{strength}/{seed}')
    row=selected.iloc[0].to_dict()
    path=root/row['path']
    if not path.is_file() or sha256_file(path)!=row['adata_sha256']:
        raise ValueError('Indexed distorted AnnData is missing or has changed.')
    saved=json.loads((root/row['parameters_path']).read_text())
    if saved['adata_sha256']!=row['adata_sha256']:
        raise ValueError('Distorted sidecar disagrees with the Stage 2 index.')
    return row,saved


def validate_data_pair(clean, distorted, assignment, splits, sidecar):
    """Validate the full clean/distorted pair, original metadata, and count-to-X reconstruction."""
    assert clean.shape==distorted.shape==(38845,500)
    targets=clean_targets(clean)
    validate_preservation(clean,distorted,assignment,targets)
    np.testing.assert_array_equal(splits.cell_id,clean.obs_names)
    np.testing.assert_array_equal(distorted.obs.stage1_split.astype(str),splits['split'])
    np.testing.assert_array_equal(splits.original_split,clean.obs.train_test_split.astype(str))
    np.testing.assert_array_equal(splits.cv_fold,clean.obs.cv_fold)
    assert set(splits['split'])=={'train','validation','test'}
    assert splits['split'].value_counts().to_dict()=={'train':31851,'validation':3539,'test':3455}
    parameters=json.loads(distorted.uns['batch_simulation_parameters_json'])
    assert parameters==sidecar['parameters']
    assert (parameters['method'],parameters['strength'],parameters['seed'])==('lognormal',1.,4101)
    expected_factor=np.exp(np.random.default_rng(np.random.SeedSequence([4101,parameters['streams']['lognormal_genes']])).standard_normal(clean.n_vars))
    factor=distorted.var.batch_B_expected_count_factor.to_numpy()
    np.testing.assert_array_equal(factor,expected_factor)
    b=assignment.technical_batch.to_numpy()=='B'
    original,modified=count_layer(clean),count_layer(distorted)
    assert (modified[~b]!=original[~b]).nnz==0
    assert (distorted.X[~b]!=clean.X[~b]).nnz==0
    assert (modified[b]!=original[b]).nnz>0 and (distorted.X[b]!=clean.X[b]).nnz>0
    reconstructed=normalize_counts(modified,targets)
    error=reconstructed-distorted.X
    max_error=float(np.abs(error.data).max()) if error.nnz else 0.
    assert max_error<2e-6
    assert matrix_digest(distorted.X)==sidecar['diagnostics']['expression_sha256']
    assert matrix_digest(modified)==sidecar['diagnostics']['count_matrix_sha256']
    baseline_gene=np.asarray(original[b].sum(0)).ravel()
    distorted_gene=np.asarray(modified[b].sum(0)).ravel()
    reliable=(baseline_gene>=100)&(distorted_gene>0)
    correlation=float(np.corrcoef(np.log(factor[reliable]),np.log(distorted_gene[reliable]/baseline_gene[reliable]))[0,1])
    assert correlation>.98
    expected=sidecar['parameters']['moments']['expected_B_total']
    total=int(modified[b].sum())
    assert abs(total-expected)<6*np.sqrt(expected)
    return {'full_shape':list(clean.shape),'batch_A_cells':int((~b).sum()),'batch_B_cells':int(b.sum()),
            'batch_A_counts_and_X_identical':True,'metadata_and_splits_identical':True,
            'count_to_expression_max_error':max_error,'batch_B_count_ratio':float(total/original[b].sum()),
            'gene_factor_log_sd':float(np.std(np.log(factor))),
            'expected_observed_log_gene_factor_correlation':correlation,
            'clean_expression_sha256':matrix_digest(clean.X),'distorted_expression_sha256':matrix_digest(distorted.X)}


def parameter_digest(module):
    """Hash trainable tensors only; data-derived cell-type profiles are intentionally excluded."""
    h=hashlib.sha256()
    for name,parameter in module.named_parameters():
        h.update(name.encode())
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def audit_registered_expression(model, adata, probe_indices):
    """Check receiver and sender tensors against modified X, while preserving the CPU RNG state."""
    import torch
    from scvi import REGISTRY_KEYS
    from amici._constants import NN_REGISTRY_KEYS
    registry=model.adata_manager.data_registry[REGISTRY_KEYS.X_KEY]
    assert registry.attr_name=='X' and registry.attr_key is None,registry
    registered=model.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY)
    assert matrix_digest(registered)==matrix_digest(adata.X)
    assert matrix_digest(registered)!=matrix_digest(adata.layers['counts'])
    before=torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        loader=model._make_data_loader(adata=adata,indices=probe_indices,batch_size=len(probe_indices),shuffle=False)
        batch=next(iter(loader))
        np.testing.assert_array_equal(batch[REGISTRY_KEYS.X_KEY].cpu().numpy(),adata.X[probe_indices].toarray())
        neighbors=batch[NN_REGISTRY_KEYS.NN_IDX_KEY].cpu().numpy()
        expected=adata.X[neighbors.ravel()].toarray().reshape(len(probe_indices),model.n_neighbors,adata.n_vars)
        np.testing.assert_array_equal(batch[NN_REGISTRY_KEYS.NN_X_KEY].cpu().numpy(),expected)
    assert torch.equal(before,torch.get_rng_state())
    return {'registry_attribute':registry.attr_name,'registry_layer':registry.attr_key,
            'registered_expression_sha256':matrix_digest(registered),'probe_receiver_cells':len(probe_indices),
            'receiver_X_and_neighbor_X_match':True,'audit_preserved_CPU_rng':True}


def expression_metrics(prediction, observed, clean_reference, batches, scenario):
    """MSE on explicit, shape-matched targets; keep A/B and clean-reference errors separate."""
    prediction=np.asarray(prediction)
    observed=np.asarray(observed)
    clean_reference=np.asarray(clean_reference)
    if prediction.shape!=observed.shape or prediction.shape!=clean_reference.shape or prediction.ndim!=2:
        raise ValueError('Prediction and both expression targets must have exactly the same 2D shape.')
    if not all(np.isfinite(x).all() for x in [prediction,observed,clean_reference]):
        raise ValueError('Nonfinite expression predictions or targets.')
    batches=np.asarray(batches)
    if batches.shape!=(len(prediction),) or not set(batches).issubset({'A','B'}):
        raise ValueError('Batch labels must match prediction rows.')
    rows=[]
    for group in ['all','A','B']:
        select=np.ones(len(prediction),dtype=bool) if group=='all' else batches==group
        error=prediction[select].astype(np.float64)-observed[select]
        clean_error=prediction[select].astype(np.float64)-clean_reference[select]
        rows.append({'scenario':scenario,'batch':group,'cells':int(select.sum()),'genes':prediction.shape[1],
                     'mse_observed':float(np.mean(error**2)),'mse_clean_reference':float(np.mean(clean_error**2))})
    return pd.DataFrame(rows)
