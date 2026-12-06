"""Count-level batch perturbations; the clean AnnData is always read-only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binom, poisson


STREAMS = {'lognormal_genes': 11, 'detection_genes': 12, 'poisson_counts': 21, 'binomial_counts': 22}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def matrix_digest(matrix):
    """Hash ordered numeric matrix content, independently of its storage dtype."""
    x = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    h = hashlib.sha256(np.asarray(x.shape, dtype='<i8').tobytes())
    for a in [x.indptr.astype('<i8'), x.indices.astype('<i8'), x.data.astype('<f8')]:
        h.update(a.tobytes())
    return h.hexdigest()


def valid_counts(matrix):
    """Reject normalized, negative, nonfinite or out-of-range expression; never round it."""
    counts = sparse.csr_matrix(matrix, copy=True)
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    values = counts.data
    if not np.isfinite(values).all() or (values < 0).any() or not np.array_equal(values, np.rint(values)):
        raise ValueError('Simulation requires finite, nonnegative, integer counts.')
    if values.size and values.max() > np.iinfo(np.int32).max:
        raise ValueError('Counts exceed int32 storage range.')
    return counts.astype(np.int32)


def count_layer(adata):
    if 'counts' not in adata.layers:
        raise ValueError("No verified count layer: simulation will not use log-normalized X as counts.")
    return valid_counts(adata.layers['counts'])


def clean_targets(clean):
    """Recover this benchmark's integer clean normalization targets without re-estimating them per arm."""
    counts = count_layer(clean)
    expm1 = clean.X.copy().tocsr()
    expm1.data = np.expm1(expm1.data)
    totals = np.asarray(expm1.sum(axis=1)).ravel()
    targets = np.rint(totals).astype(np.float32)
    if not np.allclose(totals, targets, rtol=2e-6, atol=2e-5):
        raise ValueError('Clean target totals are not the audited integer targets for this benchmark.')
    normalized = normalize_counts(counts, targets)
    delta = normalized - clean.X
    if delta.nnz and np.max(np.abs(delta.data)) > 2e-6:
        raise ValueError('Counts do not reconstruct the validated clean expression.')
    return targets


def normalize_counts(counts, targets):
    totals = np.asarray(counts.sum(axis=1)).ravel()
    factors = np.divide(targets, totals, out=np.zeros_like(targets, dtype=np.float32), where=totals > 0)
    result = counts.astype(np.float32).multiply(factors[:, None]).tocsr()
    result.data = np.log1p(result.data)
    result.eliminate_zeros()
    return result


def assign_batches(clean, stage1_splits, seed, grid=(4, 4), bounds=((0, 3200), (0, 2800))):
    """Randomize half of every type × subtype × tile × Stage-1-split stratum to B."""
    if not np.array_equal(stage1_splits.cell_id.to_numpy(), clean.obs_names.to_numpy()):
        raise ValueError('Stage-1 splits must match the clean cell order.')
    xy = np.asarray(clean.obsm['spatial'])
    bins = []
    for axis in range(2):
        lo, hi = bounds[axis]
        if np.any((xy[:, axis] < lo) | (xy[:, axis] > hi)):
            raise ValueError('Spatial coordinates fall outside the configured bounds.')
        bins.append(np.minimum(((xy[:, axis]-lo)/(hi-lo)*grid[axis]).astype(int), grid[axis]-1))
    assignment = pd.DataFrame({
        'cell_id': clean.obs_names.to_numpy(),
        'cell_type': clean.obs.cell_type.astype(str).to_numpy(),
        'subtype': clean.obs.subtype.astype(str).to_numpy(),
        'spatial_region': [f'x{x}_y{y}' for x, y in zip(*bins)],
        'stage1_split': stage1_splits['split'].to_numpy(),
        'technical_batch': 'A',
    })
    rng = np.random.default_rng(seed)
    group_cols = ['cell_type', 'subtype', 'spatial_region', 'stage1_split']
    for positions in assignment.groupby(group_cols, sort=True).indices.values():
        order = rng.permutation(positions)
        # Odd strata receive an independent random tie-break, not a systematic excess of A.
        n_b = len(order)//2 + (int(rng.integers(2)) if len(order) % 2 else 0)
        assignment.loc[order[:n_b], 'technical_batch'] = 'B'
    return assignment


def _rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([int(seed), STREAMS[stream]]))


def perturb_counts(counts, batch, method, strength, seed):
    """Return perturbed counts, one shared Batch-B gene vector, and conditional count moments.

    Common inverse-CDF uniforms couple strengths within each sampling family.
    A is never sampled. Structural zero entries remain zero for every method.
    """
    counts = valid_counts(counts)
    batch = np.asarray(batch)
    if batch.shape != (counts.shape[0],) or not set(batch).issubset({'A', 'B'}):
        raise ValueError('Batch labels must be A/B and match count rows.')
    n_genes = counts.shape[1]
    factor = np.ones(n_genes, dtype=np.float64)
    strength = float(strength)
    if not np.isfinite(strength):
        raise ValueError('Strength must be finite.')
    family = 'identity'
    if method == 'no_distortion':
        if strength != 0:
            raise ValueError('No-distortion strength must be zero.')
    elif method == 'stochastic_resampling':
        if strength != 0:
            raise ValueError('Stochastic control strength must be zero.')
        family = 'poisson'
    elif method == 'lognormal':
        if strength < 0:
            raise ValueError('Sigma must be nonnegative.')
        factor = np.exp(strength * _rng(seed, 'lognormal_genes').standard_normal(n_genes))
        family = 'poisson'
    elif method == 'library_size':
        if strength <= 0:
            raise ValueError('Library-size factor must be positive.')
        factor[:] = strength
        family = 'poisson'
    elif method == 'capture_thinning':
        if not 0 <= strength <= 1:
            raise ValueError('Capture probability must be in [0,1].')
        factor[:] = strength
        family = 'binomial'
    elif method == 'gene_detection':
        if strength < 0:
            raise ValueError('Detection severity must be nonnegative.')
        factor = np.exp(-strength * np.abs(_rng(seed, 'detection_genes').standard_normal(n_genes)))
        family = 'binomial'
    else:
        raise ValueError(f'Unknown simulation method: {method}')
    if not np.isfinite(factor).all():
        raise ValueError('Gene multipliers overflowed; use a smaller strength.')
    rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
    select = batch[rows] == 'B'
    n = counts.data[select].astype(np.int64)
    f = factor[counts.indices[select]]
    expected = float(np.sum(n*f))
    variance = float(np.sum(n*f*(1-f))) if family == 'binomial' else (expected if family == 'poisson' else 0.)
    changed = counts.copy()
    if family != 'identity':
        uniform = _rng(seed, f'{family}_counts').uniform(np.finfo(float).eps, 1., size=len(n))
        sampled = poisson.ppf(uniform, n*f) if family == 'poisson' else binom.ppf(uniform, n, f)
        if not np.isfinite(sampled).all() or (sampled > np.iinfo(np.int32).max).any():
            raise ValueError('Generated counts exceed supported range.')
        changed.data[select] = sampled.astype(np.int32)
        changed.eliminate_zeros()
    moments = {'sampling_family': family, 'expected_B_total': expected, 'conditional_B_total_variance': variance,
               'shared_B_gene_factor_log_sd': float(np.std(np.log(factor))) if (factor > 0).all() else None,
               'shared_B_gene_factor_mean': float(factor.mean())}
    return changed, factor, moments


def make_simulation(clean, assignment, targets, method, strength, seed, provenance):
    """Build a standalone AnnData with perturbed counts and clean-compatible continuous X."""
    if not np.array_equal(assignment.cell_id.to_numpy(), clean.obs_names.to_numpy()):
        raise ValueError('Batch assignment cell order differs from clean.')
    original = count_layer(clean)
    batch = assignment.technical_batch.to_numpy()
    counts, factor, moments = perturb_counts(original, batch, method, strength, seed)
    # Normalize only B, preserving original A bits. Entirely unchanged B rows also stay exact.
    changed = np.asarray((counts != original).sum(axis=1)).ravel() > 0
    expression = clean.X.tolil(copy=True)
    if changed.any():
        expression[changed] = normalize_counts(counts[changed], targets[changed])
    expression = expression.tocsr()
    result = ad.AnnData(X=expression, obs=clean.obs.copy(deep=True), var=clean.var.copy(deep=True),
                        obsm={k: np.array(v, copy=True) for k, v in clean.obsm.items()},
                        uns=clean.uns.copy(), layers={'counts': counts})
    for key in ['technical_batch', 'spatial_region', 'stage1_split']:
        result.obs[key] = pd.Categorical(assignment[key].to_numpy())
    result.obs['clean_normalization_target'] = targets
    result.var['batch_B_expected_count_factor'] = factor
    parameters = {'method': method, 'strength': float(strength), 'seed': int(seed),
                  'distorted_batch': 'B', 'reference_batch': 'A', 'moments': moments,
                  'normalization': 'clean frozen per-cell target totals, log1p; unchanged rows copied exactly',
                  'streams': STREAMS, 'provenance': provenance}
    result.uns['batch_simulation_parameters_json'] = json.dumps(parameters, sort_keys=True, allow_nan=False)
    return result, parameters


def validate_preservation(clean, simulated, assignment, targets):
    """Check all source metadata, identities, geometry, reference counts and reference expression."""
    np.testing.assert_array_equal(clean.obs_names, simulated.obs_names)
    np.testing.assert_array_equal(clean.var_names, simulated.var_names)
    pd.testing.assert_frame_equal(clean.obs, simulated.obs[clean.obs.columns], check_categorical=True)
    pd.testing.assert_frame_equal(clean.var, simulated.var[clean.var.columns], check_categorical=True)
    for key in clean.obsm:
        np.testing.assert_array_equal(clean.obsm[key], simulated.obsm[key])
    if simulated.raw is not None:
        raise AssertionError('Do not hide conflicting expression in .raw.')
    counts = count_layer(simulated)
    b = assignment.technical_batch.to_numpy() == 'B'
    assert (counts[~b] != count_layer(clean)[~b]).nnz == 0
    assert (simulated.X[~b] != clean.X[~b]).nnz == 0
    assert np.isfinite(simulated.X.data).all() and (simulated.X.data >= 0).all()
    assert np.array_equal(simulated.obs.technical_batch.astype(str), assignment.technical_batch)
    expected = normalize_counts(counts, targets)
    error = expected-simulated.X
    assert error.nnz == 0 or np.abs(error.data).max() < 2e-6
    empty = np.asarray(count_layer(clean).sum(1)).ravel() == 0
    assert counts[empty].nnz == 0 and simulated.X[empty].nnz == 0


def expression_diagnostics(clean, simulated, assignment, parameters):
    """Full-dataset count and expression changes, with conditional expectations and gene effects."""
    original, observed = count_layer(clean), count_layer(simulated)
    old_total = np.asarray(original.sum(1)).ravel()
    new_total = np.asarray(observed.sum(1)).ravel()
    old_detected = np.diff(original.indptr)
    new_detected = np.diff(observed.indptr)
    delta = simulated.X-clean.X
    sq = np.asarray(delta.multiply(delta).sum(1)).ravel()
    cells = assignment.copy()
    for key, value in {'clean_library_size': old_total, 'library_size': new_total,
                       'clean_detected_genes': old_detected, 'detected_genes': new_detected,
                       'normalized_expression_rmse': np.sqrt(sq/clean.n_vars)}.items():
        cells[key] = value
    summaries = []
    for batch in ['A', 'B']:
        mask = assignment.technical_batch.to_numpy() == batch
        summaries.append({'batch': batch, 'cells': int(mask.sum()),
            'total_count_ratio': float(new_total[mask].sum()/old_total[mask].sum()),
            'median_library_size': float(np.median(new_total[mask])),
            'zero_count_cells': int((new_total[mask] == 0).sum()),
            'mean_detected_genes': float(new_detected[mask].mean()),
            'normalized_expression_rmse': float(np.sqrt(sq[mask].sum()/(mask.sum()*clean.n_vars)))})
    b = assignment.technical_batch.to_numpy() == 'B'
    gene_old = np.asarray(original[b].sum(0)).ravel().astype(float)
    gene_new = np.asarray(observed[b].sum(0)).ravel().astype(float)
    factors = simulated.var.batch_B_expected_count_factor.to_numpy()
    genes = pd.DataFrame({'gene': clean.var_names, 'clean_B_total': gene_old, 'observed_B_total': gene_new,
        'expected_factor': factors, 'observed_factor': np.divide(gene_new, gene_old, out=np.full_like(gene_old,np.nan), where=gene_old>0)})
    moments = parameters['moments']
    sigma = np.sqrt(moments['conditional_B_total_variance'])
    z = float((new_total[b].sum()-moments['expected_B_total'])/sigma) if sigma>0 else 0.
    reliable = (gene_old >= 100) & (gene_new > 0) & (factors > 0)
    log_expected = np.log(factors[reliable])
    log_observed = np.log(gene_new[reliable]/gene_old[reliable])
    gene_correlation = float(np.corrcoef(log_expected,log_observed)[0,1]) if np.std(log_expected)>1e-12 else None
    extra = {'conditional_total_z': z, 'reliable_genes': int(reliable.sum()),
             'expected_observed_log_gene_factor_correlation': gene_correlation,
             'observed_log_gene_factor_sd': float(np.std(log_observed)),
             'clean_count_matrix_sha256': matrix_digest(original),
             'count_matrix_sha256': matrix_digest(observed),
             'clean_expression_sha256': matrix_digest(clean.X),
             'expression_sha256': matrix_digest(simulated.X)}
    return cells, pd.DataFrame(summaries), genes, extra


def simulation_specs(config):
    methods = [('no_distortion',[0.]),('stochastic_resampling',[0.]),
               ('lognormal',config['lognormal_sigmas']),('library_size',config['library_size_factors']),
               ('capture_thinning',config['capture_probabilities']),('gene_detection',config['gene_detection_severities'])]
    for seed in config['simulation_seeds']:
        for method, strengths in methods:
            for strength in strengths:
                tag = format(float(strength), 'g').replace('.', 'p').replace('-', 'm')
                yield {'id': f'{method}_{tag}_seed{seed}', 'method':method, 'strength':float(strength),'seed':seed}
