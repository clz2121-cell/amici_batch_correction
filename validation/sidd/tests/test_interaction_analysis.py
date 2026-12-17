"""Scientific scoring and geometry guards for the interpretation notebook."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from amici_batch_effects.interaction_analysis import ablation_statistics,top_indices,overlap_summary,select_region
from amici_batch_effects.benchmarks import gene_ranking


def test_signed_contribution_and_official_gene_score_are_consistent():
    rng=np.random.default_rng(51)
    observed=rng.gamma(2.,1.,(30,5)).astype(np.float32)
    full=rng.normal(0,.1,observed.shape).astype(np.float32)
    change=(observed*.1+rng.normal(0,.1,observed.shape)).astype(np.float32)
    change[:,2]*=-1
    ablated=full-change
    stats=ablation_statistics(full,ablated,observed)
    np.testing.assert_allclose(stats.contribution,(full-ablated).mean(0))
    np.testing.assert_allclose(stats.ablation_mse,(ablated**2-full**2).mean(0))
    score=stats.z.to_numpy().copy();score[stats.contribution<0]=0
    np.testing.assert_allclose(score,gene_ranking(full,ablated,observed))
    assert (stats.q>=stats.p).all() and stats.contribution.iloc[2]<0


def test_constant_expression_has_zero_z_not_infinite_dot_size():
    x=np.zeros((10,3),dtype=np.float32)
    s=ablation_statistics(x,x,x)
    assert (s.z==0).all() and np.isfinite(s.to_numpy()).all()


def test_topk_ties_and_positive_recovery_use_fixed_edge_units():
    np.testing.assert_array_equal(top_indices([.5,.5,.2],2),[0,1])
    row=overlap_summary([.9,.8,.1,.0],[.0,.9,.8,.1],[1,0,1,0],2)
    assert row['n_overlap']==1 and row['jaccard']==pytest.approx(1/3)
    assert row['clean_tp']==1 and row['distorted_tp']==1
    assert row['clean_fp']==1 and row['n_positive']==2


def test_region_selection_ignores_predictions_and_requires_both_endpoints():
    coords=np.array([[0.,0.],[5.,5.],[100.,100.],[105.,105.],[150.,150.]])
    edges=pd.DataFrame({'class':[1,1,0],'score':[.1,.9,.5]})
    receiver=np.array([0,2,0]);sender=np.array([1,3,4])
    a,mask=select_region(edges,coords,receiver,sender,half_width=10.)
    edges['score']=[100.,0.,-100.]
    b,other=select_region(edges,coords,receiver,sender,half_width=10.)
    assert a==b and a['center_index']==0
    np.testing.assert_array_equal(mask,[True,False,False])
    np.testing.assert_array_equal(mask,other)


def test_invalid_topk_scores_are_rejected():
    with pytest.raises(AssertionError):top_indices([.8,np.nan],1)
    with pytest.raises(AssertionError):overlap_summary([.1],[.2],[0],1)
