"""Held-out scoring for the two existing, independently trained AMICI models."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve


def gene_ranking(base_residual, ablated_residual, expression):
    """Pinned AMICIAblationModule.compute z score, followed by the official sign filter.

    Restrict rows before calling this function for held-out or batch-specific scores.
    These are ranking scores, not calibrated gene discovery probabilities.
    """
    assert base_residual.shape == ablated_residual.shape == expression.shape
    n, genes = expression.shape
    assert n > 2 and all(np.isfinite(x).all() for x in (base_residual, ablated_residual, expression))
    diff = base_residual - ablated_residual
    stacked = torch.stack([torch.tensor(np.abs(diff).T, dtype=torch.float32),
                           torch.tensor(expression.T, dtype=torch.float32)], dim=1).reshape(2 * genes, -1)
    corr = torch.corrcoef(stacked)[torch.arange(0, 2 * genes, 2), torch.arange(1, 2 * genes, 2)]
    corr = torch.nan_to_num(corr, nan=0., posinf=0., neginf=0.)
    scores = torch.zeros_like(corr)
    valid = corr.abs() < 1
    scores[valid] = corr[valid] * np.sqrt(n - 2) / torch.sqrt(1 - corr[valid] ** 2)
    scores = torch.nan_to_num(scores).numpy()
    scores[diff.mean(0) < 0] = 0
    return scores


def ap_and_curve(table):
    """Average precision (not trapezoidal PR AUC); no-positive cases are undefined."""
    y, score = table['class'].to_numpy(dtype=int), table.score.to_numpy(dtype=float)
    assert len(y) and set(np.unique(y)) <= {0, 1} and np.isfinite(score).all()
    row = dict(n_candidates=len(y), n_positive=int(y.sum()), prevalence=float(y.mean()))
    if y.sum() == 0:
        row.update(average_precision=np.nan, status='undefined_no_positive_labels')
        return row, pd.DataFrame(columns=['precision', 'recall', 'threshold'])
    precision, recall, threshold = precision_recall_curve(y, score)
    row.update(average_precision=float(average_precision_score(y, score)), status='valid')
    return row, pd.DataFrame(dict(precision=precision, recall=recall, threshold=np.r_[threshold, np.nan]))


def align_scores(clean, distorted, keys):
    """Require identical candidate keys, labels and order before paired comparisons."""
    assert not clean.duplicated(keys).any() and not distorted.duplicated(keys).any()
    a = clean.set_index(keys)
    b = distorted.set_index(keys)
    assert len(a) == len(b) and a.index.isin(b.index).all()
    b = b.reindex(a.index)
    np.testing.assert_array_equal(a['class'], b['class'])
    assert np.isfinite(a.score).all() and np.isfinite(b.score).all()
    return a.reset_index(), b.reset_index()


def paired_ranks(clean, distorted, keys, within_receiver=False):
    """Average ranks for ties; positive rank change means worse distorted-model rank."""
    a, b = align_scores(clean, distorted, keys)
    out = a[keys + ['class']].copy()
    out['clean_score'], out['distorted_score'] = a.score.to_numpy(), b.score.to_numpy()
    for name, table in [('clean', a), ('distorted', b)]:
        out[name + '_rank'] = table.score.rank(ascending=False, method='average').to_numpy()
        if within_receiver:
            out[name + '_within_receiver_rank'] = table.groupby('cell_idx').score.rank(ascending=False, method='average').to_numpy()
    out['rank_change'] = out.distorted_rank - out.clean_rank
    out['percentile_rank_change'] = out.rank_change / max(len(out) - 1, 1)
    if within_receiver:
        out['within_receiver_rank_change'] = out.distorted_within_receiver_rank - out.clean_within_receiver_rank
    return out
