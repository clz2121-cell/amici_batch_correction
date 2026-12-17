#!/usr/bin/env python3
"""PC1-guided technical batch stress test for the AMICI breast cancer dataset.

Contrasts (1) a cell-type-specific, PC1-aligned gene-count rate shift
with (2) a nonlinear PC1-state-dependent shift. These are NOT Carly's
literal additive PCA back-projections and are NOT proven realistic batches.

Only Batch B is resampled, with a matched Poisson-only control. Biological
labels, training/test identities, spatial coordinates and cell ordering remain
unchanged. Count matrices stay nonnegative integers, with original zero entries
kept zero. The clean normalization targets are held fixed.
"""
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
from scipy.stats import poisson
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from umap import UMAP

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from amici_batch_effects.simulation import count_layer, clean_targets, normalize_counts
from amici_batch_effects.visualization import select_cohort
from sigma_amici_sweep import dataset_path


def matrix_dense(matrix):
    if hasattr(matrix, 'toarray'):
        return matrix.toarray()
    return np.asarray(matrix)


def filename(method, sigma):
    if method == 'poisson0':
        return 'poisson0.h5ad'
    return f'{method}_sigma{str(sigma).replace(".", "p")}.h5ad'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--strengths', nargs='+', type=float, default=[0.25, 0.5, 1.0])
    p.add_argument('--max-log-factor', type=float, default=1.5)
    p.add_argument('--plot', action='store_true')
    args = p.parse_args()

    if not all(x > 0 for x in args.strengths):
        raise ValueError('Strengths must be positive.')

    out = ROOT / 'results/pc1_nonlinear_v2' / f'sim_seed_{args.seed}'
    data = out / 'datasets'
    data.mkdir(parents=True, exist_ok=True)

    clean = ad.read_h5ad(ROOT / 'data/raw/breast_cancer_42.h5ad')
    assert clean.shape == (38845, 500), clean.shape
    original_counts = count_layer(clean)
    targets = clean_targets(clean)
    cell_types = clean.obs['cell_type'].astype(str).to_numpy()
    names = sorted(np.unique(cell_types))
    type_index = pd.Categorical(cell_types, categories=names).codes

    reference = ad.read_h5ad(dataset_path(1.0), backed='r')
    try:
        np.testing.assert_array_equal(reference.obs_names, clean.obs_names)
        batch = reference.obs['technical_batch'].astype(str).to_numpy().copy()
    finally:
        reference.file.close()
    assert set(batch) == {'A', 'B'}
    is_b = batch == 'B'
    b_rows = np.flatnonzero(is_b)
    n_obs, n_genes = clean.shape

    # Learn PC1 from clean non-test cells, not from the distorted dataset.
    fit_pool = np.flatnonzero(
        clean.obs['train_test_split'].astype(str).to_numpy() == 'train'
    )
    rng = np.random.default_rng(42)
    fit_rows = rng.choice(fit_pool, min(12000, len(fit_pool)), replace=False)
    scaler = StandardScaler()
    X_fit = scaler.fit_transform(matrix_dense(clean.X[fit_rows]).astype(np.float32))
    pca = PCA(n_components=35, svd_solver='randomized', random_state=42)
    pca.fit(X_fit)
    # Unit RMS weights; mean absolute log-rate change is on a comparable scale
    # across 500 genes instead of being attenuated by unit-L2 PCA loadings.
    pc1_gene = pca.components_[0].astype(np.float64)
    pc1_gene /= np.sqrt(np.mean(pc1_gene ** 2))

    clean_scores = pca.transform(
        scaler.transform(matrix_dense(clean.X).astype(np.float32))
    ).astype(np.float32)
    pc1 = clean_scores[:, 0].astype(np.float64)
    pc1_state = np.zeros(n_obs, dtype=np.float64)
    for ct in names:
        m = cell_types == ct
        # Clean non-test statistics prevent using test outcomes to pick effect sizes.
        train_m = m[fit_pool]
        mu = float(np.mean(pc1[fit_pool][train_m]))
        sd = float(np.std(pc1[fit_pool][train_m]))
        pc1_state[m] = (pc1[m] - mu) / max(sd, 1e-6)

    shift_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 11]))
    signs = shift_rng.choice([-1.0, 1.0], size=len(names))
    magnitudes = shift_rng.uniform(0.7, 1.3, size=len(names))
    directions = signs * magnitudes

    # Draw the same uniform random variates for every rate scenario.
    # Inverse-CDF Poisson sampling couples the random sampling noise.
    original_rows = np.repeat(np.arange(n_obs), np.diff(original_counts.indptr))
    nonzero_b_mask = is_b[original_rows]
    gene_idx = original_counts.indices[nonzero_b_mask]
    cell_idx = original_rows[nonzero_b_mask]
    original_values = original_counts.data[nonzero_b_mask].astype(np.float64)
    uniforms = np.random.default_rng(
        np.random.SeedSequence([args.seed, 99])
    ).uniform(np.finfo(float).eps, 1 - np.finfo(float).eps, size=len(original_values))

    conditions = [('poisson0', 0.0)] + [
        (method, sigma)
        for sigma in args.strengths
        for method in ['pc1_linear', 'pc1_nonlinear']
    ]
    manifest = []
    metrics = []

    # A fixed reference classifier measures whether biology survives each arm.
    cohort_meta = pd.DataFrame({
        'cell_id': clean.obs_names.astype(str),
        'cell_type': cell_types, 'technical_batch': batch,
    })
    cohort = select_cohort(cohort_meta, n=4096, seed=42)
    x_clean_cohort = matrix_dense(clean.X[cohort]).astype(np.float32)
    clean_cohort_pcs = pca.transform(scaler.transform(x_clean_cohort))

    # Exact same model for both clean and distorted biological retention.
    from sklearn.neighbors import KNeighborsClassifier
    train_A = np.flatnonzero(~is_b)
    # Subsample only the reference for speed, keeping identical coordinates.
    if len(train_A) > 12000:
        train_A = np.random.default_rng(42).choice(train_A, 12000, replace=False)
    type_classifier = KNeighborsClassifier(n_neighbors=15, weights='distance')
    type_classifier.fit(clean_scores[train_A], cell_types[train_A])
    clean_type_accuracy = float(np.mean(
        type_classifier.predict(clean_scores[b_rows]) == cell_types[b_rows]
    ))

    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    print('Clean PC1 explained variance:', round(float(pca.explained_variance_ratio_[0]), 4))
    print('Reference biological kNN accuracy in Batch B:', round(clean_type_accuracy, 4))
    print('PC1 directions:', dict(zip(names, np.round(directions, 3))), flush=True)

    for method, sigma in conditions:
        if method == 'poisson0':
            log_factor = np.zeros_like(original_values)
        else:
            # Linear arm: constant PC1-aligned gene effect within each type.
            # Nonlinear arm: technical effect depends nonlinearly on the cell's
            # CLEAN, within-type standardized PC1 state (not on changed X).
            state = (
                np.ones(len(cell_idx), dtype=np.float64)
                if method == 'pc1_linear'
                else 1.0 + 0.75 * np.tanh(pc1_state[cell_idx])
            )
            log_factor = (
                sigma * directions[type_index[cell_idx]]
                * pc1_gene[gene_idx] * state
            )
        clip_rate = float(np.mean(np.abs(log_factor) > args.max_log_factor))
        capped_log_factor = np.clip(log_factor, -args.max_log_factor, args.max_log_factor)
        lambdas = original_values * np.exp(capped_log_factor)
        new_values = poisson.ppf(uniforms, lambdas)
        if not np.all(np.isfinite(new_values)) or np.max(new_values) > np.iinfo(np.int32).max:
            raise ValueError(f'Invalid count values in {method}, sigma {sigma}')

        changed_counts = original_counts.astype(np.int64, copy=True)
        changed_counts.data[nonzero_b_mask] = new_values.astype(np.int64)
        changed_counts.eliminate_zeros()
        changed_rows = np.flatnonzero(np.asarray(
            (changed_counts != original_counts).sum(axis=1)
        ).ravel() > 0)
        assert np.all(is_b[changed_rows])

        X = clean.X.tolil(copy=True)
        if len(changed_rows):
            X[changed_rows, :] = normalize_counts(
                changed_counts[changed_rows], targets[changed_rows]
            )
        result = clean.copy()
        result.X = X.tocsr()
        result.layers['counts'] = changed_counts
        result.obs['technical_batch'] = pd.Categorical(batch)
        result.var['pc1_scaled_loading'] = pc1_gene.astype(np.float32)
        result.uns['pc1_technical_stress_test'] = json.dumps({
            'method': method, 'sigma': sigma, 'seed': args.seed,
            'max_log_factor': args.max_log_factor,
            'pc1_fit': 'clean non-test cells',
            'nonlinear_state_modifier': '1 + 0.75*tanh(within-celltype PC1 z-score)',
            'simulated_batch': 'B only',
            'sampling': 'paired poisson quantile',
            'normalization': 'original clean per-cell targets with log1p',
        })
        assert (result.X[~is_b] != clean.X[~is_b]).nnz == 0
        assert (changed_counts[~is_b] != original_counts[~is_b]).nnz == 0
        np.testing.assert_array_equal(result.obs_names, clean.obs_names)
        np.testing.assert_array_equal(result.obsm['spatial'], clean.obsm['spatial'])
        assert np.isfinite(result.X.data).all()
        assert (changed_counts.data >= 0).all()

        out_file = data / filename(method, sigma)
        result.write_h5ad(out_file, compression='gzip')

        changed_fraction = float((changed_counts[is_b] != original_counts[is_b]).nnz / (len(b_rows) * n_genes))
        expression_change = float(
            np.abs(result.X[is_b] - clean.X[is_b]).sum() / (len(b_rows) * n_genes)
        )
        counts_old = np.asarray(original_counts[is_b].sum(axis=1)).ravel()
        counts_new = np.asarray(changed_counts[is_b].sum(axis=1)).ravel()
        retained = float(counts_new.sum() / max(1, counts_old.sum()))
        transformed_pcs = pca.transform(scaler.transform(
            matrix_dense(result.X[b_rows]).astype(np.float32)
        ))
        celltype_accuracy = float(np.mean(
            type_classifier.predict(transformed_pcs) == cell_types[b_rows]
        ))

        manifest.append({
            'method': method, 'sigma': sigma, 'seed': args.seed,
            'file': str(out_file.relative_to(ROOT)),
            'clip_fraction_of_nonzero_entries': clip_rate,
            'changed_fraction_B_all_entries': changed_fraction,
            'mean_abs_log_expression_change_B': expression_change,
            'total_B_count_ratio': retained,
            'clean_B_celltype_knn_accuracy': clean_type_accuracy,
            'distorted_B_celltype_knn_accuracy': celltype_accuracy,
        })
        for ct in names:
            rows = np.flatnonzero(cell_types == ct)
            y = is_b[rows].astype(int)
            x = matrix_dense(result.X[rows]).astype(np.float32)
            classifier = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, solver='liblinear', max_iter=1000)
            )
            auc = cross_val_score(classifier, x, y, cv=folds,
                                  scoring='roc_auc', n_jobs=1)
            metrics.append({
                'method': method, 'sigma': sigma, 'seed': args.seed,
                'cell_type': ct, 'batch_AUROC': float(auc.mean()),
                'AUROC_sd_folds': float(auc.std(ddof=1)),
            })
        mac_auc = next(m["batch_AUROC"] for m in metrics[-len(names):]
                       if m["cell_type"] == "Macrophages")
        print(f'Saved {out_file.name}: AUROC Mac={mac_auc:.3f}, '
              f'changed={changed_fraction:.3%}, '
              f'logfactor_clip={clip_rate:.2%}, celltype_accuracy={celltype_accuracy:.4f}',
              flush=True)
        del result

    pd.DataFrame(manifest).to_csv(out / 'simulation_qc.csv', index=False)
    auc_df = pd.DataFrame(metrics)
    auc_df.to_csv(out / 'batch_AUROC_by_celltype.csv', index=False)
    print('\n=== BATCH AUROC BY CELL TYPE ===')
    print(auc_df.pivot_table(index=['method','sigma'], columns='cell_type',
                             values='batch_AUROC').round(3).to_string())
    print('\n=== SIMULATION QC ===')
    print(pd.DataFrame(manifest).drop(columns=['file']).round(4).to_string(index=False))

    if args.plot:
        strength = max(args.strengths)
        plots = [('Clean', None),
                 ('Poisson-only control', data / filename('poisson0', 0.0)),
                 (f'PC1 linear σ={strength}', data / filename('pc1_linear', strength)),
                 (f'PC1 nonlinear σ={strength}', data / filename('pc1_nonlinear', strength))]
        from matplotlib.lines import Line2D
        mapper = UMAP(n_neighbors=15, min_dist=0.3, n_epochs=300,
                      random_state=42, n_jobs=1)
        clean_uv = mapper.fit_transform(clean_cohort_pcs)
        bounds = [clean_uv.min(axis=0), clean_uv.max(axis=0)]
        results = []
        for label, file in plots:
            uv = clean_uv.copy()
            if file is not None:
                sim = ad.read_h5ad(file)
                affected = np.flatnonzero(is_b[cohort])
                Xb = matrix_dense(sim.X[cohort[affected]]).astype(np.float32)
                uv[affected] = mapper.transform(
                    pca.transform(scaler.transform(Xb))
                )
            results.append((label, uv))
            bounds[0] = np.minimum(bounds[0], uv.min(axis=0))
            bounds[1] = np.maximum(bounds[1], uv.max(axis=0))
        fig, axes = plt.subplots(1, 4, figsize=(19, 5), sharex=True, sharey=True)
        colors = {'A': '#3d80bb', 'B': '#d96565'}
        for ax, (label, uv) in zip(axes, results):
            idx = np.random.default_rng(7).permutation(len(cohort))
            ax.scatter(uv[idx, 0], uv[idx, 1],
                       c=[colors[batch[cohort[j]]] for j in idx],
                       s=4, alpha=.68, linewidths=0)
            ax.set_title(label)
            ax.set_xlim(bounds[0][0] - 1, bounds[1][0] + 1)
            ax.set_ylim(bounds[0][1] - 1, bounds[1][1] + 1)
            ax.set_xticks([]); ax.set_yticks([])
        axes[-1].legend(handles=[Line2D([0],[0],marker='o',color='w',
                markerfacecolor=v,label=f'Batch {k}',markersize=7)
                for k,v in colors.items()], loc='lower right')
        fig.suptitle('Clean-reference UMAP | PC1-guided technical batch effects')
        fig.tight_layout()
        fig.savefig(out / 'fixed_reference_umap.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print('Saved', out / 'fixed_reference_umap.png')

        # Data-based dose curves: do observed count-fold changes depend on PC1?
        # These are the same observed counts that AMICI would receive.
        focus_types = ['Macrophages', 'DCIS', 'T_Cells', 'Endothelial']
        lin = ad.read_h5ad(data / filename('pc1_linear', strength))
        nonlin = ad.read_h5ad(data / filename('pc1_nonlinear', strength))
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, ct in zip(axes.flat, focus_types):
            rr = np.flatnonzero(is_b & (cell_types == ct))
            # Pick an expressed gene with appreciable PC1 loading.
            means = np.asarray(original_counts[rr].mean(axis=0)).ravel()
            gene = int(np.argmax(means * np.abs(pc1_gene)))
            z = pc1_state[rr]
            qs = np.quantile(z, np.linspace(0, 1, 9))
            old = matrix_dense(original_counts[rr, gene]).ravel()
            x_lin = matrix_dense(lin.layers['counts'][rr, gene]).ravel()
            x_non = matrix_dense(nonlin.layers['counts'][rr, gene]).ravel()
            observed = {'Linear': x_lin, 'Nonlinear': x_non}
            centers, curves = [], {label: [] for label in observed}
            for j in range(8):
                selected = (z >= qs[j]) & (z <= qs[j+1] if j == 7 else z < qs[j+1])
                if not np.any(selected):
                    continue
                centers.append(float(np.mean(z[selected])))
                for label, x in observed.items():
                    curves[label].append(float(np.log(
                        (x[selected].sum() + 0.5) / (old[selected].sum() + 0.5)
                    )))
            for label, curve in curves.items():
                ax.plot(centers, curve, 'o-', ms=4, label=label)
            ax.set_title(f'{ct}: {clean.var_names[gene]}')
            ax.set_xlabel('Clean within-type PC1 z-score')
            ax.set_ylabel('Observed log count ratio B / clean B')
            ax.axhline(0, color='gray', lw=0.7, alpha=0.6)
        axes.flat[0].legend()
        fig.suptitle('Observed gene-level PC1 dose-response (same Batch B cells)')
        fig.tight_layout()
        fig.savefig(out / 'observed_pc1_nonlinearity.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print('Saved', out / 'observed_pc1_nonlinearity.png')

    print('\nDONE:', out)


if __name__ == '__main__':
    main()
