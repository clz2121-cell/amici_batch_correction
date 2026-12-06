"""Auditable held-out summaries of the pinned AMICI interpretation methods."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from .simulation import sha256_file


def ablation_statistics(full_residual, ablated_residual, expression):
    """Exact AMICI diff/ablation/correlation-derived Z and per-panel BH formulas.

    Z is AMICI's correlation-derived ranking statistic, not a calibrated test
    of the clean-versus-distorted difference. Spatial observations are dependent.
    """
    assert full_residual.shape == ablated_residual.shape == expression.shape
    n, genes = expression.shape
    assert n > 2 and all(np.isfinite(x).all() for x in (full_residual, ablated_residual, expression))
    difference = full_residual - ablated_residual
    stacked = torch.stack([torch.tensor(np.abs(difference).T, dtype=torch.float32),
                           torch.tensor(expression.T, dtype=torch.float32)], dim=1).reshape(2*genes, -1)
    corr = torch.corrcoef(stacked)[torch.arange(0, 2*genes, 2), torch.arange(1, 2*genes, 2)]
    corr = torch.nan_to_num(corr, nan=0., posinf=0., neginf=0.)
    z = torch.zeros_like(corr)
    valid = corr.abs() < 1
    z[valid] = corr[valid]*np.sqrt(n-2)/torch.sqrt(1-corr[valid]**2)
    z = torch.nan_to_num(z).numpy()
    p = 1-norm.cdf(z)
    q = multipletests(p, method='fdr_bh')[1]
    return pd.DataFrame({'contribution':difference.mean(0), 'ablation_mse':(ablated_residual**2-full_residual**2).mean(0),
                         'z':z, 'p':p, 'q':q, 'nl10_q':-np.log10(np.maximum(q, 1e-8)), 'n_receivers':n})


def heldout_ablation(model, adata, receiver, senders, test_ids, path, provenance, head=None):
    """Call AMICI's supported residual routine; cache only matched held-out rows.

    The upstream routine has no indices parameter, so evaluate its receiver
    population with full context and restrict rows before computing statistics.
    A matching, hash-verified local result may be reused on notebook replay.
    """
    from amici.interpretation import AMICIAblationModule
    path = Path(path)
    sidecar = path.with_suffix('.json')
    ct_idx = np.flatnonzero(adata.obs.cell_type.to_numpy() == receiver)
    selected = np.isin(adata.obs_names[ct_idx], test_ids)
    ids = adata.obs_names[ct_idx[selected]].to_numpy(dtype=str)
    request = dict(provenance, receiver=receiver, senders=list(senders), head=head,
                   genes=adata.var_names.to_list(), cell_ids=ids.tolist())
    if path.exists():
        saved = json.loads(sidecar.read_text())
        assert saved['request'] == request and saved['sha256'] == sha256_file(path), path
        with np.load(path, allow_pickle=False) as f:
            result = {key:f[key] for key in f.files}
    else:
        with torch.inference_mode():
            full, observed = AMICIAblationModule._get_ct_residuals_for_ablated_head(
                model, receiver, adata=adata, ablate_heads=head is not None, head_idx=-1 if head is None else head)
            result = dict(cell_ids=ids, genes=adata.var_names.to_numpy(dtype=str), observed=observed.values[selected],
                          full_residual=full.values[selected], senders=np.array(senders, dtype=str))
            ablated = []
            for sender in senders:
                residual, obs = AMICIAblationModule._get_ct_residuals_for_ablated_head(
                    model, receiver, adata=adata, ablate_heads=head is not None,
                    head_idx=-1 if head is None else head, ablated_neighbor_ct=sender)
                np.testing.assert_array_equal(observed.values, obs.values)
                ablated.append(residual.values[selected])
            result['ablated_residual'] = np.stack(ablated)
        np.savez_compressed(path, **result)
        sidecar.write_text(json.dumps({'request':request, 'sha256':sha256_file(path)}, indent=2)+'\n')
    np.testing.assert_array_equal(result['cell_ids'], ids)
    np.testing.assert_array_equal(result['genes'], adata.var_names)
    np.testing.assert_array_equal(result['observed'], adata[ids].X.toarray())
    assert result['ablated_residual'].shape == (len(senders), len(ids), adata.n_vars)
    assert np.isfinite(result['full_residual']).all() and np.isfinite(result['ablated_residual']).all()
    return result


def top_indices(scores, k):
    """Stable score order; tied candidates retain the original fixed spatial order."""
    scores = np.asarray(scores, dtype=float)
    assert np.isfinite(scores).all() and k > 0
    return np.argsort(-scores, kind='stable')[:min(k, len(scores))]


def overlap_summary(clean_scores, distorted_scores, labels, k):
    labels = np.asarray(labels, dtype=bool)
    assert len(clean_scores) == len(distorted_scores) == len(labels) and labels.sum() > 0
    a, b = top_indices(clean_scores, k), top_indices(distorted_scores, k)
    both = len(set(a) & set(b))
    return {'k':len(a), 'n_candidates':len(labels), 'n_positive':int(labels.sum()), 'n_overlap':both,
            'overlap_fraction':both/len(a), 'jaccard':both/(2*len(a)-both),
            'clean_tp':int(labels[a].sum()), 'distorted_tp':int(labels[b].sum()),
            'clean_fp':int((~labels[a]).sum()), 'distorted_fp':int((~labels[b]).sum()),
            'clean_recall':float(labels[a].sum()/labels.sum()), 'distorted_recall':float(labels[b].sum()/labels.sum())}


def select_region(edges, coordinates, receiver_indices, sender_indices, half_width=125.):
    """Choose a geometry/GT-only square: maximum positive edges, then least clutter.

    Candidate centers are true-positive held-out receivers. No model scores enter
    selection. Both endpoints must lie within the square. The selected region is
    GT-enriched and is not an unbiased estimate of whole-tissue performance.
    """
    labels = edges['class'].to_numpy(dtype=bool)
    centers = np.unique(receiver_indices[labels])
    assert len(centers)
    best = None
    for index in centers:
        xy = coordinates[index]
        within = (np.abs(coordinates-xy) <= half_width).all(axis=1)
        mask = within[receiver_indices] & within[sender_indices]
        key = (-int(labels[mask].sum()), int(mask.sum()), int(index))
        if best is None or key < best[0]:
            best = (key, index, mask)
    return {'center_index':int(best[1]), 'center':coordinates[best[1]].tolist(), 'half_width_um':half_width,
            'n_positive':-best[0][0], 'n_candidates':best[0][1]}, best[2]
