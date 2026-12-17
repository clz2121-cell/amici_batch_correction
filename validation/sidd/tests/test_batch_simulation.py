"""Simulation invariants and distributional checks; toy counts are only test fixtures."""
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from amici_batch_effects.simulation import (
    assign_batches, clean_targets, count_layer, expression_diagnostics,
    make_simulation, matrix_digest, normalize_counts, perturb_counts, validate_preservation, valid_counts,
)


@pytest.fixture
def experiment():
    rng = np.random.default_rng(8)
    values = rng.poisson(30,size=(600,40)).astype(np.int32)
    values[:4] = 0
    counts = sparse.csr_matrix(values)
    targets = np.full(600,1200,dtype=np.float32)
    targets[:4] = 0
    clean = ad.AnnData(X=normalize_counts(counts,targets),layers={'counts':counts},
                      obs=pd.DataFrame({'cell_type':pd.Categorical(np.tile(['ct1','ct2','ct3'],200)),
                                        'subtype':pd.Categorical(np.tile(['s1','s2'],300)),
                                        'train_test_split':pd.Categorical(np.where(np.arange(600)%5,'train','test')),
                                        'cv_fold':np.arange(600)%3},index=[f'c{i}' for i in range(600)]))
    clean.obsm['spatial'] = rng.uniform(0,100,size=(600,2))
    splits = pd.DataFrame({'cell_id':clean.obs_names,'split':clean.obs.train_test_split.astype(str).to_numpy()})
    assignment = assign_batches(clean,splits,72,grid=(3,3),bounds=((0,100),(0,100)))
    return clean,assignment,targets,splits


@pytest.mark.parametrize('values',[[0.2,1.],[np.nan,1.],[-1.,2.],[np.inf,0.]])
def test_invalid_counts_rejected(values):
    with pytest.raises(ValueError):
        valid_counts(sparse.csr_matrix([values]))


def test_missing_counts_does_not_use_normalized_x():
    with pytest.raises(ValueError):
        count_layer(ad.AnnData(np.ones((3,2),dtype=np.float32)))


def test_assignment_reproducible_balanced_and_changes_with_seed(experiment):
    clean,assignment,_,splits = experiment
    again = assign_batches(clean,splits,72,grid=(3,3),bounds=((0,100),(0,100)))
    pd.testing.assert_frame_equal(assignment,again)
    other = assign_batches(clean,splits,73,grid=(3,3),bounds=((0,100),(0,100)))
    assert not assignment.technical_batch.equals(other.technical_batch)
    strata = assignment.groupby(['cell_type','subtype','spatial_region','stage1_split']).technical_batch.value_counts().unstack(fill_value=0)
    assert (abs(strata.get('A',0)-strata.get('B',0))<=1).all()


@pytest.mark.parametrize('method,strength',[('no_distortion',0),('stochastic_resampling',0),('lognormal',.5),
                                           ('library_size',1.5),('capture_thinning',.5),('gene_detection',.5)])
def test_reproducibility_reference_and_metadata(experiment,method,strength):
    clean,assignment,targets,_ = experiment
    original_x,original_counts = matrix_digest(clean.X),matrix_digest(count_layer(clean))
    np.testing.assert_allclose(clean_targets(clean),targets)
    first,parameters = make_simulation(clean,assignment,targets,method,strength,4101,{})
    second,_ = make_simulation(clean,assignment,targets,method,strength,4101,{})
    validate_preservation(clean,first,assignment,targets)
    assert matrix_digest(first.X)==matrix_digest(second.X)
    assert matrix_digest(first.layers['counts'])==matrix_digest(second.layers['counts'])
    assert matrix_digest(clean.X)==original_x and matrix_digest(count_layer(clean))==original_counts
    if method=='no_distortion':
        assert (first.X!=clean.X).nnz==0
        assert (first.layers['counts']!=clean.layers['counts']).nnz==0
    else:
        third,_ = make_simulation(clean,assignment,targets,method,strength,4102,{})
        assert matrix_digest(first.layers['counts'])!=matrix_digest(third.layers['counts'])
    _,summary,_,extra = expression_diagnostics(clean,first,assignment,parameters)
    assert summary.set_index('batch').loc['A','normalized_expression_rmse']==0
    assert abs(extra['conditional_total_z'])<6


def test_capture_is_bounded_and_coupled_monotonically(experiment):
    clean,assignment,_,_ = experiment
    counts = count_layer(clean)
    high,_,_ = perturb_counts(counts,assignment.technical_batch,'capture_thinning',.9,4101)
    low,_,_ = perturb_counts(counts,assignment.technical_batch,'capture_thinning',.5,4101)
    assert (low>high).nnz==0 and (high>counts).nnz==0
    np.testing.assert_array_equal(high.toarray()[:4],np.zeros((4,40)))
    gene_low,_,_ = perturb_counts(counts,assignment.technical_batch,'gene_detection',1.,4101)
    gene_high,_,_ = perturb_counts(counts,assignment.technical_batch,'gene_detection',.25,4101)
    assert (gene_low>gene_high).nnz==0 and (gene_high>counts).nnz==0


def test_shared_gene_effects_and_observed_strength(experiment):
    clean,assignment,targets,_ = experiment
    spread=[]
    for sigma in [.25,.5,1.]:
        result,parameters = make_simulation(clean,assignment,targets,'lognormal',sigma,4101,{})
        _,_,genes,extra = expression_diagnostics(clean,result,assignment,parameters)
        spread.append(np.std(np.log(genes.expected_factor)))
        assert extra['expected_observed_log_gene_factor_correlation']>.98
        assert abs(extra['conditional_total_z'])<6
    np.testing.assert_allclose(np.array(spread)/[.25,.5,1.],spread[0]/.25,rtol=1e-12)
    # High-depth toy fixture makes the empirical log-gene distortion order identifiable.
    empirical=[]
    for sigma in [.25,.5,1.]:
        result,parameters = make_simulation(clean,assignment,targets,'lognormal',sigma,4101,{})
        empirical.append(expression_diagnostics(clean,result,assignment,parameters)[3]['observed_log_gene_factor_sd'])
    assert np.all(np.diff(empirical)>0)


def test_library_counts_have_requested_mean_change(experiment):
    clean,assignment,targets,_ = experiment
    ratios=[]
    for factor in [.5,.75,1.5]:
        result,parameters = make_simulation(clean,assignment,targets,'library_size',factor,4101,{})
        _,summary,_,extra = expression_diagnostics(clean,result,assignment,parameters)
        ratio=summary.set_index('batch').loc['B','total_count_ratio']
        assert abs(ratio-factor)<.02
        assert abs(extra['conditional_total_z'])<6
        ratios.append(ratio)
    assert np.all(np.diff(ratios)>0)


@pytest.mark.parametrize('method,strength',[('capture_thinning',1.1),('library_size',0),('lognormal',-.1),('gene_detection',-.1)])
def test_invalid_strength_rejected(experiment,method,strength):
    clean,assignment,_,_ = experiment
    with pytest.raises(ValueError):
        perturb_counts(count_layer(clean),assignment.technical_batch,method,strength,4101)


def test_h5ad_round_trip_preserves_counts_and_labels(experiment,tmp_path):
    clean,assignment,targets,_ = experiment
    result,_ = make_simulation(clean,assignment,targets,'lognormal',.5,4101,{})
    path=tmp_path/'simulation.h5ad'
    result.write_h5ad(path,compression='gzip')
    reread=ad.read_h5ad(path)
    validate_preservation(clean,reread,assignment,targets)
    assert matrix_digest(reread.layers['counts'])==matrix_digest(result.layers['counts'])


def test_zero_effect_endpoints_match_their_negative_controls(experiment):
    clean,assignment,_,_=experiment
    counts=count_layer(clean)
    batch=assignment.technical_batch
    poisson_control,_,_=perturb_counts(counts,batch,'stochastic_resampling',0,4101)
    for method,strength in [('lognormal',0),('library_size',1)]:
        null,_,_=perturb_counts(counts,batch,method,strength,4101)
        assert (null!=poisson_control).nnz==0
    for method,strength in [('capture_thinning',1),('gene_detection',0)]:
        null,_,_=perturb_counts(counts,batch,method,strength,4101)
        assert (null!=counts).nnz==0


def test_neighbor_graph_excludes_self_even_for_zero_ties():
    from amici_batch_effects.visualization import knn_indices
    x=np.random.default_rng(10).normal(size=(60,8)).astype(np.float32)
    x[:5]=0
    nn=knn_indices(sparse.csr_matrix(x),10)
    assert nn.shape==(60,10)
    assert not (nn==np.arange(60)[:,None]).any()
    np.testing.assert_array_equal(nn,knn_indices(sparse.csr_matrix(x.copy()),10))
