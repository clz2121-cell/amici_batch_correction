"""Saved-coordinate alignment, within-type null expectations, and matched-control contrasts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from amici_batch_effects.comparisons import (
    CONDITION_COLORS, matching_coordinates, within_type_neighbors, control_contrasts,
    plot_saved_comparisons,
)


def fixture_coordinates():
    types=np.repeat(['DCIS','Macrophages'],6)
    batch=np.tile(['A','A','A','B','B','B'],2)
    cohort=pd.DataFrame({'cell_id':[f'cell_{i}' for i in range(12)],'cell_type':types,'technical_batch':batch})
    frames=[]
    for label,offset in [('clean',0.),('distorted',.2)]:
        frame=cohort.copy()
        frame['condition']=label
        frame['UMAP1']=np.arange(12,dtype=float)+offset
        frame['UMAP2']=np.arange(12,dtype=float)/2+offset
        frames.append(frame)
    return cohort,pd.concat(frames,ignore_index=True)


def test_alignment_uses_same_batch_b_ids_even_when_source_rows_shuffled():
    cohort,coordinates=fixture_coordinates()
    clean,distorted=matching_coordinates(coordinates.sample(frac=1,random_state=81),cohort)
    np.testing.assert_array_equal(clean.cell_id,distorted.cell_id)
    np.testing.assert_array_equal(clean.cell_id,cohort.cell_id)
    selected=clean.technical_batch=='B'
    assert selected.sum()==6
    np.testing.assert_allclose(distorted.loc[selected,'UMAP1']-clean.loc[selected,'UMAP1'],.2)
    assert CONDITION_COLORS=={'clean':'#0072B2','distorted':'#E69F00'}


def test_duplicate_or_missing_coordinate_id_is_rejected():
    cohort,coordinates=fixture_coordinates()
    broken=coordinates.copy()
    broken.loc[1,'cell_id']=broken.loc[0,'cell_id']
    with pytest.raises(AssertionError): matching_coordinates(broken,cohort)
    with pytest.raises(AssertionError): matching_coordinates(coordinates.iloc[:-1],cohort)


def test_batch_metadata_disagreement_is_rejected():
    cohort,coordinates=fixture_coordinates()
    broken=coordinates.copy()
    broken.loc[12,'technical_batch']='B'
    with pytest.raises(AssertionError): matching_coordinates(broken,cohort)


def test_within_type_enrichment_has_finite_population_null_and_excludes_other_types():
    cohort,_=fixture_coordinates()
    # Two biological types occupy the same coordinates. Neighbors must still stay within type.
    pcs=np.tile(np.array([[0.,0.],[.1,0.],[.2,0.],[10.,0.],[10.1,0.],[10.2,0.]]),(2,1))
    values=within_type_neighbors(pcs,pcs.copy(),cohort,k=1)
    np.testing.assert_allclose(values.expected_same_batch_fraction,2/5)
    np.testing.assert_allclose(values.distorted_same_batch_fraction,1.)
    np.testing.assert_allclose(values.distorted_batch_enrichment,2.5)
    np.testing.assert_allclose(values.batch_enrichment_change_from_clean,0.)
    np.testing.assert_allclose(values.within_type_pca_neighbor_preservation,1.)
    assert (values.type_cells==6).all()


def test_knn_preservation_and_batch_enrichment_respond_to_changed_pca():
    cohort,_=fixture_coordinates()
    # Start with interleaved A/B coordinates; move B together in the second dimension.
    pc=np.column_stack([np.tile([0.,2.,4.,1.,3.,5.],2),np.repeat([0.,100.],6)])
    shifted=pc.copy()
    shifted[cohort.technical_batch=='B',1]+=20
    values=within_type_neighbors(pc,shifted,cohort,k=1)
    assert values.distorted_batch_enrichment.mean()>values.clean_batch_enrichment.mean()
    assert values.within_type_pca_neighbor_preservation.mean()<1


def test_control_contrasts_match_seed_and_type_instead_of_pooling():
    rows=[]
    for seed in [7,8]:
        for ct in ['DCIS','Macrophages']:
            for method,value in [('no_distortion',seed),('stochastic_resampling',seed+1),('lognormal',seed+3)]:
                rows.append({'seed':seed,'cell_type':ct,'query_batch':'B','method':method,'score':value})
    table=pd.DataFrame(rows)
    comparisons=control_contrasts(table,['seed','cell_type','query_batch'],['score'])
    effect=comparisons[comparisons.method=='lognormal']
    np.testing.assert_allclose(effect[effect.control=='no_distortion'].score_difference,3)
    np.testing.assert_allclose(effect[effect.control=='stochastic_resampling'].score_difference,2)


def test_saved_plots_do_not_fit_any_embedding_and_distorted_cells_appear_once(tmp_path,monkeypatch):
    from sklearn.decomposition import PCA
    from umap import UMAP
    def forbidden(*args,**kwargs):
        raise AssertionError('Saved-coordinate plots must not refit PCA or UMAP')
    monkeypatch.setattr(PCA,'fit',forbidden)
    monkeypatch.setattr(UMAP,'fit',forbidden)
    monkeypatch.setattr(UMAP,'fit_transform',forbidden)
    cohort,coordinates=fixture_coordinates()
    clean,distorted=matching_coordinates(coordinates,cohort)
    record=plot_saved_comparisons(clean,distorted,{'method':'test','strength':1.,'seed':7},tmp_path)
    assert record['overlay_B_pairs']==6 and record['overlay_points']==12
    assert record['distorted_unique_cells']==12
    points=pd.read_csv(tmp_path/'batch_B_overlay_points.csv.gz')
    assert set(points.technical_batch)=={'B'}
    assert not points.duplicated(['condition','cell_id']).any()
    for name in ['batch_B_clean_vs_distorted','distorted_technical_batches','cell_type_technical_batches']:
        assert (tmp_path/f'{name}.png').stat().st_size>1000
