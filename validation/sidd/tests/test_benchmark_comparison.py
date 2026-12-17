"""Guard the evaluation units, undefined AP policy, alignment and tied ranks."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from amici_batch_effects.benchmarks import ap_and_curve, align_scores, paired_ranks, gene_ranking


def test_ap_is_average_precision_and_ties_remain_ties():
    table=pd.DataFrame({'class':[1,0,1,0], 'score':[1.,1.,0.,0.]})
    row,curve=ap_and_curve(table)
    assert row['n_candidates']==4 and row['n_positive']==2 and row['prevalence']==.5
    assert row['average_precision']==.5
    np.testing.assert_array_equal(curve.recall,[1.,.5,0.])


def test_no_positive_panel_is_undefined_not_zero():
    row,curve=ap_and_curve(pd.DataFrame({'class':[0,0],'score':[.8,.1]}))
    assert np.isnan(row['average_precision']) and row['status']=='undefined_no_positive_labels'
    assert curve.empty and row['n_candidates']==2


def test_alignment_rejects_changed_labels_or_candidate_universe():
    a=pd.DataFrame({'cell_idx':['a','b'],'class':[1,0],'score':[.8,.2]})
    b=a.iloc[::-1].copy()
    x,y=align_scores(a,b,['cell_idx'])
    np.testing.assert_array_equal(x.cell_idx,y.cell_idx)
    b.loc[b.cell_idx=='a','class']=0
    with pytest.raises(AssertionError): align_scores(a,b,['cell_idx'])
    with pytest.raises(AssertionError): align_scores(a,a.iloc[:1],['cell_idx'])


def test_sender_rank_is_edge_rank_and_local_rank_uses_receiver():
    a=pd.DataFrame({'cell_idx':['r1','r1','r2','r2'],'neighbor_idx':['s1','s2','s1','s2'],'class':[1,0,1,0],'score':[.8,.8,.7,.1]})
    b=a.copy(); b['score']=[.1,.9,.8,.8]
    out=paired_ranks(a,b,['cell_idx','neighbor_idx'],within_receiver=True)
    np.testing.assert_allclose(out.clean_rank,[1.5,1.5,3.,4.])
    np.testing.assert_allclose(out.clean_within_receiver_rank,[1.5,1.5,1.,2.])
    assert out.rank_change.iloc[0]>0
    assert out.within_receiver_rank_change.iloc[2]==.5


def test_gene_formula_matches_independent_pearson_calculation():
    x=np.array([[1.,0.,4.],[2.,1.,2.],[4.,3.,1.],[5.,2.,3.],[8.,4.,5.]],dtype=np.float32)
    full=np.zeros_like(x)
    ablated=-np.array([[.2,.4,-.5],[.1,.28,-.1],[.6,.15,-.3],[.8,.25,-.2],[1.2,.05,-.8]],dtype=np.float32)
    scores=gene_ranking(full,ablated,x)
    expected=[]
    for i in range(x.shape[1]):
        r=pearsonr(np.abs(full[:,i]-ablated[:,i]),x[:,i]).statistic
        expected.append(0. if (full[:,i]-ablated[:,i]).mean()<0 else r*np.sqrt(3)/np.sqrt(1-r*r))
    np.testing.assert_allclose(scores,expected,rtol=1e-5,atol=1e-5)
