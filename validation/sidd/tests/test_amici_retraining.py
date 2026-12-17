"""Stage 4 input/registry and metric validation; no model is trained by these tests."""
from pathlib import Path
import json
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from amici_batch_effects.retraining import (
    select_distorted_artifact,validate_data_pair,audit_registered_expression,expression_metrics,
)
from amici_batch_effects.simulation import sha256_file


@pytest.fixture(scope='module')
def actual_pair():
    row,sidecar=select_distorted_artifact(ROOT)
    cfg=json.loads((ROOT/'configs/clean_baseline.json').read_text())
    clean=ad.read_h5ad(ROOT/cfg['dataset'])
    distorted=ad.read_h5ad(ROOT/row['path'])
    assignment=pd.read_csv(ROOT/'results/batch_simulation/manifests/batch_assignment.csv',dtype={'cell_id':str})
    splits=pd.read_csv(ROOT/'results/clean_baseline/manifests/splits.csv',dtype={'cell_id':str})
    return clean,distorted,assignment,splits,sidecar


def test_actual_artifact_selection_is_unique_and_checksum_valid():
    row,sidecar=select_distorted_artifact(ROOT)
    assert row['method']=='lognormal' and row['strength']==1 and row['seed']==4101
    assert sha256_file(ROOT/row['path'])==sidecar['adata_sha256']
    with pytest.raises(ValueError): select_distorted_artifact(ROOT,seed=-1)


def test_full_data_pair_and_modified_count_reconstruction(actual_pair):
    report=validate_data_pair(*actual_pair)
    assert report['full_shape']==[38845,500]
    assert report['batch_A_counts_and_X_identical'] is True
    assert report['count_to_expression_max_error']<2e-6
    assert report['expected_observed_log_gene_factor_correlation']>.98
    assert report['batch_B_count_ratio']>1.5


def test_changed_metadata_is_rejected(actual_pair):
    clean,distorted,assignment,splits,sidecar=actual_pair
    invalid=distorted.copy()
    invalid.obs.iloc[0,invalid.obs.columns.get_loc('cv_fold')]=999
    with pytest.raises(AssertionError): validate_data_pair(clean,invalid,assignment,splits,sidecar)


def test_changed_batch_b_expression_is_rejected(actual_pair):
    clean,distorted,assignment,splits,sidecar=actual_pair
    invalid=distorted.copy()
    b=np.flatnonzero(assignment.technical_batch.to_numpy()=='B')
    row=next(i for i in b if invalid.X.indptr[i+1]>invalid.X.indptr[i])
    invalid.X.data[invalid.X.indptr[row]]+=.1
    with pytest.raises(AssertionError): validate_data_pair(clean,invalid,assignment,splits,sidecar)


def test_frozen_ground_truth_is_shared(actual_pair):
    _,_,_,_,sidecar=actual_pair
    for name,expected in sidecar['parameters']['provenance']['ground_truth_sha256'].items():
        assert sha256_file(ROOT/'results/clean_baseline/ground_truth'/name)==expected
        assert sha256_file(ROOT/'results/batch_simulation/ground_truth'/name)==expected


@pytest.fixture(scope='module')
def small_registered_data(actual_pair):
    # Input validation uses real existing rows; no additional distortion is simulated.
    distorted=actual_pair[1]
    positions=np.concatenate([np.flatnonzero(distorted.obs.cell_type.to_numpy()==ct)[:12]
                              for ct in distorted.obs.cell_type.cat.categories])
    return distorted[positions].copy()


def test_amici_receiver_and_sender_loader_use_x_without_advancing_rng(small_registered_data):
    from amici import AMICI
    data=small_registered_data.copy()
    AMICI.setup_anndata(data,layer=None,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
    model=AMICI(data,n_heads=14,value_l1_penalty_coef=1e-5)
    indices=np.flatnonzero(data.obs.technical_batch.astype(str).to_numpy()=='B')[:7]
    before=torch.get_rng_state().clone()
    audit=audit_registered_expression(model,data,indices)
    assert torch.equal(before,torch.get_rng_state())
    assert audit['registry_attribute']=='X' and audit['registry_layer'] is None
    assert audit['receiver_X_and_neighbor_X_match'] is True


def test_accidental_count_layer_registration_is_rejected(small_registered_data):
    from amici import AMICI
    data=small_registered_data.copy()
    AMICI.setup_anndata(data,layer='counts',labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
    model=AMICI(data,n_heads=14,value_l1_penalty_coef=1e-5)
    with pytest.raises(AssertionError): audit_registered_expression(model,data,np.arange(7))


def test_mse_uses_explicit_targets_and_batch_subsets():
    prediction=np.zeros((4,5),dtype=np.float32)
    observed=np.ones((4,5),dtype=np.float32)
    reference=np.full((4,5),2.,dtype=np.float32)
    table=expression_metrics(prediction,observed,reference,['A','B','A','B'],'fixture')
    np.testing.assert_allclose(table.mse_observed,1.)
    np.testing.assert_allclose(table.mse_clean_reference,4.)
    assert table.cells.tolist()==[4,2,2]


def test_mse_rejects_broadcasting_and_nonfinite_predictions():
    with pytest.raises(ValueError):
        expression_metrics(np.zeros((4,1,5)),np.zeros((4,5)),np.zeros((4,5)),['A','B','A','B'],'fixture')
    with pytest.raises(ValueError):
        expression_metrics(np.full((4,5),np.nan),np.zeros((4,5)),np.zeros((4,5)),['A','B','A','B'],'fixture')
