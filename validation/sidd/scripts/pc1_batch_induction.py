#!/usr/bin/env python3
"""PC1 batch shift adapted from Carly's notebook to the original AMICI tissue.

Per-cell-type signed PC1 shifts affect only Batch B. Save genuine integer count
layers and their matched frozen-target log-normalized X, not clipped floats alone.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from umap import UMAP

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from amici_batch_effects.simulation import count_layer, clean_targets, normalize_counts
from amici_batch_effects.visualization import select_cohort
from sigma_amici_sweep import dataset_path as old_sigma_dataset_path


def as_dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def balanced_integer_counts(weights: np.ndarray, totals: np.ndarray) -> np.ndarray:
    """Project nonnegative weights to integer counts with exact library totals.

    Originally empty cells remain empty. Previously nonempty cells are not
    silently allowed to lose every gene. Largest-remainder allocation is
    deterministic and introduces no independent sequencing noise.
    """
    weights = np.asarray(weights, dtype=np.float64)
    totals = np.asarray(totals, dtype=np.int64)
    if weights.ndim != 2 or totals.shape != (weights.shape[0],):
        raise ValueError("Mismatched weights and totals dimensions")
    if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(totals < 0):
        raise ValueError("Weights and totals must be finite and nonnegative")
    denom = weights.sum(axis=1, keepdims=True)
    if np.any((totals > 0) & (denom[:, 0] <= 0)):
        raise ValueError("A formerly nonempty cell lost all gene weights")
    expected = np.divide(weights, denom, out=np.zeros_like(weights), where=denom > 0)
    expected *= totals[:, None]
    base = np.floor(expected).astype(np.int64)
    extra = totals - base.sum(axis=1)
    if np.any(extra < 0) or np.any(extra > weights.shape[1]):
        raise ValueError("Rounding remainder outside valid range")
    for i, k in enumerate(extra):
        if k:
            fractional = expected[i] - base[i]
            selected = np.argpartition(-fractional, int(k) - 1)[:int(k)]
            base[i, selected] += 1
    if not np.array_equal(base.sum(axis=1), totals):
        raise AssertionError("Count totals changed")
    if np.any(base > np.iinfo(np.int32).max):
        raise OverflowError("Gene count exceeds int32 range")
    return base.astype(np.int32)

def load_clean_batch():
    path = ROOT / 'data/raw/breast_cancer_42.h5ad'
    clean = ad.read_h5ad(path)
    reference = ad.read_h5ad(old_sigma_dataset_path(1.0), backed='r')
    try:
        np.testing.assert_array_equal(clean.obs_names, reference.obs_names)
        batch = reference.obs['technical_batch'].astype(str).to_numpy().copy()
    finally:
        reference.file.close()
    assert clean.shape == (38845, 500), clean.shape
    assert set(batch) == {'A', 'B'}
    return clean, batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--strengths', type=float, nargs='+', default=[0.5, 1., 2.])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cohort-size', type=int, default=4096)
    ap.add_argument('--only-qc', action='store_true', help='Reuse generated H5AD files')
    args = ap.parse_args()

    out = ROOT / 'results/pc1_batch_induction' / f'seed_{args.seed}'
    datadir = out / 'datasets'
    figdir = out / 'figures'
    datadir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    clean, batch = load_clean_batch()
    types = clean.obs['cell_type'].astype(str).to_numpy()
    celltypes = sorted(np.unique(types))
    counts = count_layer(clean)
    targets = clean_targets(clean)
    original_totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    B = batch == 'B'
    Bidx = np.flatnonzero(B)

    # Reproduce Carly's underlying PCA operation: center/scale log expression,
    # cap scaled entries at +/-10, then calculate PC1.
    Xclean = as_dense(clean.X).astype(np.float32)
    scaler = StandardScaler()
    Xscaled = np.clip(scaler.fit_transform(Xclean), -10., 10.)
    pca = PCA(n_components=35, svd_solver='randomized', random_state=42)
    PC = pca.fit_transform(Xscaled)
    gene_direction = pca.components_[0] * scaler.scale_
    rng = np.random.default_rng(args.seed)
    ct_direction = {
        ct: float(rng.uniform(0.5, 1.5) * rng.choice([-1, 1]))
        for ct in celltypes
    }
    ct_sd = {
        ct: float(np.std(PC[types == ct, 0], ddof=1))
        for ct in celltypes
    }
    base_delta = {ct: ct_sd[ct] * ct_direction[ct] for ct in celltypes}
    (out / 'design.json').write_text(json.dumps({
        'method': 'Carly-style PCA PC1 per-cell-type shift with count projection',
        'source': str(ROOT / 'data/raw/breast_cancer_42.h5ad'),
        'seed': args.seed, 'batch_B_only': True,
        'strengths': args.strengths,
        'per_cell_type_pc1_sd': ct_sd,
        'per_cell_type_signed_multiplier': ct_direction,
        'per_cell_type_base_delta': base_delta,
        'counts': 'largest remainder integer projection at original library size',
        'X': 'original frozen normalization target, log1p',
        'PCA': 'center/scale clean X, clip scaled values at +/-10, PCA(35)',
    }, indent=2))
    print('PC1 explained variance fraction:', round(float(pca.explained_variance_ratio_[0]), 5), flush=True)
    print('Original dataset:', clean.shape, 'Batch B:', len(Bidx), flush=True)
    print('Per-cell-type PC1 shifts at strength 1:', base_delta, flush=True)

    all_rows = []
    assignment = pd.DataFrame({
        'cell_id': clean.obs_names.astype(str),
        'cell_type': types, 'technical_batch': batch,
    })
    cohort = select_cohort(assignment, n=args.cohort_size, seed=42)
    cohort_batch = batch[cohort]
    cohort_type = types[cohort]
    clean_pc = PC[cohort, :35]
    # Diagnostic: can a classifier trained on unchanged Batch A still recover
    # biological cell types in distorted Batch B? This detects major identity loss.
    bio_clf = KNeighborsClassifier(n_neighbors=15)
    bio_clf.fit(clean_pc[cohort_batch == 'A'], cohort_type[cohort_batch == 'A'])
    bio_baseline = accuracy_score(cohort_type[cohort_batch == 'B'],
                                  bio_clf.predict(clean_pc[cohort_batch == 'B']))
    print('Clean A->B cell-type kNN accuracy:', round(bio_baseline, 4), flush=True)
    reducer = UMAP(n_neighbors=15, min_dist=0.3, n_epochs=300,
                   random_state=42, n_jobs=1)
    clean_uv = reducer.fit_transform(clean_pc)
    uv_map = {'clean': clean_uv}
    result_paths = {}
    labels = {'clean': 'Clean'}

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for strength in args.strengths:
        label = f'pc1_strength{str(strength).replace(".", "p")}_seed{args.seed}'
        path = datadir / f'{label}.h5ad'
        deltas = np.array([strength * base_delta[ct] for ct in types[Bidx]], dtype=np.float32)
        if not path.exists() or not args.only_qc:
            # Shift only B cells in log-normalized gene expression.
            shifted_raw = Xclean[Bidx].astype(np.float64) + deltas[:, None] * gene_direction[None, :]
            negative_rate = float(np.mean(shifted_raw < 0))
            high_clip_rate = float(np.mean(shifted_raw > 20))
            shifted = np.clip(shifted_raw, 0., 20.)
            weights = np.expm1(shifted)
            new_b = balanced_integer_counts(weights, original_totals[Bidx])
            modified_counts = counts.tolil(copy=True)
            modified_counts[Bidx, :] = sparse.csr_matrix(new_b)
            modified_counts = modified_counts.tocsr()
            modified_counts.eliminate_zeros()
            modified_x = clean.X.tolil(copy=True)
            modified_x[Bidx, :] = normalize_counts(modified_counts[Bidx], targets[Bidx])

            result = clean.copy()
            result.X = modified_x.tocsr()
            result.layers['counts'] = modified_counts
            result.obs['technical_batch'] = pd.Categorical(batch)
            result.obs['pc1_shift'] = np.zeros(clean.n_obs, dtype=np.float32)
            result.obs.loc[B, 'pc1_shift'] = deltas
            result.uns['pc1_batch_simulation_json'] = json.dumps({
                'strength': strength, 'seed': args.seed,
                'fraction_negative_preclip_B': negative_rate,
                'fraction_high_clipped_B': high_clip_rate,
                'celltype_base_delta': base_delta,
            }, sort_keys=True)
            assert (result.X[~B] != clean.X[~B]).nnz == 0
            assert (result.layers['counts'][~B] != counts[~B]).nnz == 0
            assert np.array_equal(
                np.asarray(result.layers['counts'].sum(axis=1)).ravel(), original_totals)
            assert np.isfinite(result.X.data).all()
            np.testing.assert_array_equal(result.obs_names, clean.obs_names)
            np.testing.assert_array_equal(result.obsm['spatial'], clean.obsm['spatial'])
            result.write_h5ad(path, compression='gzip')
            print(f'Saved {path.name}; negative clipping {negative_rate:.1%}, high clipping {high_clip_rate:.1%}', flush=True)
            del result, modified_counts, modified_x, new_b, weights
        else:
            print('Reusing:', path, flush=True)

        simulated = ad.read_h5ad(path)
        result_paths[label] = path
        labels[label] = f'PC1 strength={strength:g}'
        simpc = pca.transform(np.clip(scaler.transform(as_dense(simulated.X[cohort])), -10., 10.))
        bio_distorted = accuracy_score(
            cohort_type[cohort_batch == 'B'],
            bio_clf.predict(simpc[cohort_batch == 'B']))
        uv = clean_uv.copy()
        uv[cohort_batch == 'B'] = reducer.transform(simpc[cohort_batch == 'B'])
        uv_map[label] = uv
        metadata = json.loads(simulated.uns['pc1_batch_simulation_json'])
        for ct in celltypes:
            idx = np.flatnonzero(types == ct)
            y = (batch[idx] == 'B').astype(int)
            Xct = as_dense(simulated.X[idx]).astype(np.float32)
            clf = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.1, solver='liblinear', max_iter=1000, random_state=42))
            aucs = cross_val_score(clf, Xct, y, scoring='roc_auc', cv=folds, n_jobs=1)
            cohort_mask = cohort_type == ct
            yco = (cohort_batch[cohort_mask] == 'B').astype(int)
            sil = silhouette_score(simpc[cohort_mask], yco, random_state=42,
                                   sample_size=min(1200, int(cohort_mask.sum())))
            bct_idx = np.flatnonzero((types == ct) & B)
            clean_ct_pc = PC[bct_idx, 0]
            realized_ct_pc = pca.transform(np.clip(scaler.transform(
                as_dense(simulated.X[bct_idx])), -10., 10.))[:, 0]
            all_rows.append({
                'strength': strength, 'seed': args.seed, 'cell_type': ct,
                'n_cells': len(idx), 'batch_AUROC': float(aucs.mean()),
                'batch_AUROC_sd': float(aucs.std(ddof=1)),
                'batch_silhouette': float(sil),
                'expected_PC1_shift': float(strength * base_delta[ct]),
                'realized_B_PC1_shift': float(np.mean(realized_ct_pc - clean_ct_pc)),
                'global_preclip_negative_fraction': metadata['fraction_negative_preclip_B'],
                'global_high_clip_fraction': metadata['fraction_high_clipped_B'],
                'clean_celltype_kNN_accuracy_B': float(bio_baseline),
                'distorted_celltype_kNN_accuracy_B': float(bio_distorted),
            })
        del simulated

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(out / 'pc1_batch_metrics.csv', index=False)
    print('\n=== PC1 SHIFT QC ===', flush=True)
    print(metrics[['strength','cell_type','batch_AUROC','batch_silhouette',
                   'expected_PC1_shift','realized_B_PC1_shift']].round(4).to_string(index=False), flush=True)

    # A single fixed clean reference UMAP: altered B coordinates are projected.
    ncols = len(uv_map)
    fig, axs = plt.subplots(2, ncols, figsize=(4.8 * ncols, 8.5), sharex=True, sharey=True)
    for j, (key, uv) in enumerate(uv_map.items()):
        for b, color in [('A', '#467fb8'), ('B', '#dc6661')]:
            m = cohort_batch == b
            axs[0, j].scatter(uv[m, 0], uv[m, 1], color=color, s=3.5, alpha=0.65,
                              lw=0, label=f'Batch {b}')
        axs[0, j].set_title(labels[key] + ' • batch')
        for k, ct in enumerate(celltypes):
            m = cohort_type == ct
            axs[1, j].scatter(uv[m, 0], uv[m, 1], s=3, alpha=.60,
                              color=plt.get_cmap('tab10')(k), lw=0, label=ct)
        axs[1, j].set_title(labels[key] + ' • cell types')
        for ax in axs[:, j]:
            ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].legend(loc='best', fontsize=8)
    axs[1, -1].legend(loc='center left', bbox_to_anchor=(1., .5), fontsize=7)
    fig.suptitle('Clean-reference UMAP; Batch B projected, A unchanged', fontsize=12)
    fig.tight_layout()
    f = figdir / 'shared_clean_reference_pc1_umaps.png'
    fig.savefig(f, dpi=170, bbox_inches='tight')
    plt.close(fig)
    # Ground truth is most interpretable when the intended PC1 shift survives
    # the count projection and biological cell-type identities remain recoverable.
    fig, ax = plt.subplots(figsize=(11, 4))
    for strength, sub in metrics.groupby('strength'):
        ax.plot(sub['cell_type'], sub['realized_B_PC1_shift'], marker='o',
                label=f'Realized strength {strength:g}')
    ax.axhline(0, color='gray', lw=.8)
    ax.set_ylabel('Mean Batch B shift projected onto original PC1')
    ax.tick_params(axis='x', rotation=40)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / 'realized_PC1_shift_by_celltype.png', dpi=170)
    plt.close(fig)
    print('\nFigures:', figdir, '\nMetrics:', out / 'pc1_batch_metrics.csv', flush=True)

if __name__ == '__main__':
    main()
