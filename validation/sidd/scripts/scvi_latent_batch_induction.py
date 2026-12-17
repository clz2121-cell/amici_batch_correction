#!/usr/bin/env python3
"""Nonlinear scVI latent-z1 batch shift for the AMICI breast-cancer benchmark.

Train a 2-layer scVI on CLEAN non-test cells, infer z for every clean cell,
shift z[:, 0] ONLY in the existing Batch B, and decode z/z_shift with the
same fixed VAE. Apply decoder fold-changes to original counts, preserving
original counts at strength 0 and avoiding VAE-denoising confounds.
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
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from umap import UMAP

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from amici_batch_effects.simulation import count_layer, clean_targets, normalize_counts
from amici_batch_effects.visualization import select_cohort
from pc1_batch_induction import load_clean_batch, as_dense, balanced_integer_counts


def decode_mean(module, latents: np.ndarray, libs: np.ndarray) -> np.ndarray:
    """Decoded NB expected counts from a fixed 2-layer scVI, with same library."""
    device = next(module.parameters()).device
    n = len(latents)
    with torch.inference_mode():
        data = module.generative(
            z=torch.as_tensor(latents, dtype=torch.float32, device=device),
            library=torch.as_tensor(libs.reshape(n, 1), dtype=torch.float32, device=device),
            batch_index=torch.zeros((n, 1), dtype=torch.int64, device=device),
        )
        # scvi-tools 1.2.2 returns the count likelihood distribution under 'px'.
        result = data['px'].mean.detach().cpu().numpy()
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError('Decoder returned non-finite or non-positive expected counts.')
    return result.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--strengths', type=float, nargs='+', default=[0.5, 1., 2.])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--latent-dim', type=int, default=0,
                    help='0 = z1 (first scVI latent coordinate), not expression PC1')
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--chunk-size', type=int, default=512)
    ap.add_argument('--max-ratio', type=float, default=5.)
    args = ap.parse_args()

    base_out = ROOT / 'results/scvi_latent_batch_induction'
    out = base_out / f'seed_{args.seed}'
    datadir = out / 'datasets'
    figdir = out / 'figures'
    modeldir = base_out / 'scvi_clean_two_layer_model'
    for p in [datadir, figdir]:
        p.mkdir(parents=True, exist_ok=True)
    clean, batch = load_clean_batch()
    counts = count_layer(clean)
    targets = clean_targets(clean)
    types = clean.obs['cell_type'].astype(str).to_numpy()
    celltypes = sorted(np.unique(types))
    B = batch == 'B'
    Bidx = np.flatnonzero(B)
    original_totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)

    import scvi
    # Keep the learned decoder fixed across perturbation seeds.
    scvi.settings.seed = 42
    # Only non-test cells are used to fit the VAE; artificial batch labels
    # are not given to the VAE as model covariates.
    mask_non_test = clean.obs['train_test_split'].astype(str).to_numpy() != 'test'
    assert mask_non_test.sum() == 35390, mask_non_test.sum()
    train_vae = clean[mask_non_test].copy()
    scvi.model.SCVI.setup_anndata(train_vae, layer='counts')

    if (modeldir / 'model.pt').exists():
        print('Reusing clean scVI checkpoint:', modeldir, flush=True)
        vae = scvi.model.SCVI.load(str(modeldir), adata=train_vae)
    else:
        print('Training clean, 2-hidden-layer scVI ...', flush=True)
        vae = scvi.model.SCVI(
            train_vae,
            n_latent=10,
            n_hidden=128,
            n_layers=2,
            gene_likelihood='nb',
            latent_distribution='normal',
        )
        vae.train(
            max_epochs=args.epochs,
            train_size=0.9,
            early_stopping=True,
            early_stopping_patience=15,
            batch_size=128,
            accelerator='gpu' if torch.cuda.is_available() else 'cpu',
            devices=1,
        )
        vae.save(str(modeldir), overwrite=False)
    print('VAE checkpoint ready:', modeldir, flush=True)
    vae.module.eval()
    # Encode the original clean count matrix. scVI transfers the train setup
    # to this clean AnnData so genes and categories stay aligned.
    z = vae.get_latent_representation(adata=clean, give_mean=True)
    assert z.shape == (clean.n_obs, 10), z.shape
    if not 0 <= args.latent_dim < z.shape[1]:
        raise ValueError('Invalid --latent-dim')
    np.save(out / 'clean_scvi_z.npy', z)

    rng = np.random.default_rng(args.seed)
    sd = {ct: float(np.std(z[types == ct, args.latent_dim], ddof=1)) for ct in celltypes}
    signed = {ct: float(rng.uniform(0.5, 1.5) * rng.choice([-1, 1])) for ct in celltypes}
    base_delta = {ct: sd[ct] * signed[ct] for ct in celltypes}
    print('Per-type latent z shifts at strength=1:', base_delta, flush=True)
    (out / 'design.json').write_text(json.dumps({
        'model': 'scvi.model.SCVI', 'layers': 2, 'hidden': 128, 'n_latent': 10,
        'training_data': 'original clean, non-test cells only',
        'latent_dimension': args.latent_dim,
        'strengths': args.strengths, 'perturbation_seed': args.seed,
        'vae_training_seed': 42,
        'per_type_base_delta': base_delta,
        'decoder_effect': 'paired ratio px.mean(z+shift)/px.mean(z) applied to original counts',
        'count_projection': 'deterministic largest-remainder rounding at original library total',
        'ratio_clip': [1 / args.max_ratio, args.max_ratio],
        'no_batch_covariate': True,
    }, indent=2))

    assignment = pd.DataFrame({
        'cell_id': clean.obs_names.astype(str),
        'cell_type': types, 'technical_batch': batch,
    })
    cohort = select_cohort(assignment, n=4096, seed=42)
    cohort_batch = batch[cohort]
    cohort_type = types[cohort]
    pca = PCA(n_components=35, random_state=42, svd_solver='randomized')
    clean_pcs = pca.fit_transform(as_dense(clean.X[cohort]).astype(np.float32))
    bio_clf = KNeighborsClassifier(n_neighbors=15)
    bio_clf.fit(clean_pcs[cohort_batch == 'A'], cohort_type[cohort_batch == 'A'])
    bio_baseline = accuracy_score(cohort_type[cohort_batch == 'B'],
                                  bio_clf.predict(clean_pcs[cohort_batch == 'B']))
    reducer = UMAP(n_neighbors=15, min_dist=0.3, n_epochs=300, random_state=42, n_jobs=1)
    uv_clean = reducer.fit_transform(clean_pcs)
    uv_map = {'clean': uv_clean}
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for strength in args.strengths:
        name = f'latent_z{args.latent_dim + 1}_strength{str(strength).replace(".","p")}_seed{args.seed}'
        path = datadir / f'{name}.h5ad'
        if not path.exists():
            changed = counts.tolil(copy=True)
            b_new = np.zeros((len(Bidx), clean.n_vars), dtype=np.int32)
            ratio_clip_num = 0
            ratio_num = 0
            curvature_sum = 0.
            curvature_n = 0
            for start in range(0, len(Bidx), args.chunk_size):
                end = min(start + args.chunk_size, len(Bidx))
                idx = Bidx[start:end]
                old = as_dense(counts[idx]).astype(np.float64)
                libs = np.log(np.maximum(1, original_totals[idx])).astype(np.float32)
                z0 = z[idx].astype(np.float32)
                d = np.array([strength * base_delta[t] for t in types[idx]], dtype=np.float32)
                zplus = z0.copy()
                zplus[:, args.latent_dim] += d
                zminus = z0.copy()
                zminus[:, args.latent_dim] -= d
                mu0 = decode_mean(vae.module, z0, libs)
                muplus = decode_mean(vae.module, zplus, libs)
                muminus = decode_mean(vae.module, zminus, libs)
                ratio = muplus / np.maximum(mu0, 1e-8)
                ratio_clip_num += int(((ratio < 1/args.max_ratio) | (ratio > args.max_ratio)).sum())
                ratio_num += ratio.size
                ratio = np.clip(ratio, 1/args.max_ratio, args.max_ratio)

                # Centered second difference measures decoder curvature along z1.
                numerator = np.linalg.norm(muplus + muminus - 2*mu0, axis=1)
                denominator = (np.linalg.norm(muplus - mu0, axis=1)
                               + np.linalg.norm(muminus - mu0, axis=1) + 1e-8)
                curvature_sum += float(np.sum(numerator / denominator))
                curvature_n += len(idx)

                # Maintain original count total. At zero shift, this returns
                # EXACT original counts (no VAE-denoising confound).
                b_new[start:end] = balanced_integer_counts(
                    old * ratio, original_totals[idx])
                if start % (args.chunk_size * 8) == 0:
                    print(f'{name}: decoded {end}/{len(Bidx)} Batch B cells', flush=True)
            changed[Bidx, :] = sparse.csr_matrix(b_new)
            changed = changed.tocsr()
            changed.eliminate_zeros()
            X = clean.X.tolil(copy=True)
            X[Bidx, :] = normalize_counts(changed[Bidx], targets[Bidx])
            result = clean.copy()
            result.X = X.tocsr()
            result.layers['counts'] = changed
            result.obs['technical_batch'] = pd.Categorical(batch)
            result.obs['scvi_latent_shift'] = np.zeros(clean.n_obs, dtype=np.float32)
            result.obs.loc[B, 'scvi_latent_shift'] = [
                strength * base_delta[t] for t in types[Bidx]]
            clip_rate = ratio_clip_num / ratio_num
            curvature = curvature_sum / curvature_n
            result.uns['scvi_latent_batch_json'] = json.dumps({
                'strength': strength, 'seed': args.seed,
                'latent_dim_zero_based': args.latent_dim,
                'ratio_clip_rate_B': clip_rate,
                'mean_decoder_curvature_B': curvature,
                'base_delta': base_delta,
            }, sort_keys=True)
            assert (result.X[~B] != clean.X[~B]).nnz == 0
            assert (result.layers['counts'][~B] != counts[~B]).nnz == 0
            np.testing.assert_array_equal(
                np.asarray(changed.sum(axis=1)).ravel(), original_totals)
            np.testing.assert_array_equal(result.obs_names, clean.obs_names)
            np.testing.assert_array_equal(result.obsm['spatial'], clean.obsm['spatial'])
            assert np.isfinite(result.X.data).all()
            result.write_h5ad(path, compression='gzip')
            print('Saved', path.name, 'ratio clip rate', f'{clip_rate:.2%}',
                  'mean decoder curvature', f'{curvature:.4f}', flush=True)
            del result, changed, X, b_new
        else:
            print('Reusing', path, flush=True)

        simulated = ad.read_h5ad(path)
        simpc = pca.transform(as_dense(simulated.X[cohort]).astype(np.float32))
        bio_distorted = accuracy_score(
            cohort_type[cohort_batch == 'B'],
            bio_clf.predict(simpc[cohort_batch == 'B']))
        uv = uv_clean.copy()
        uv[cohort_batch == 'B'] = reducer.transform(simpc[cohort_batch == 'B'])
        uv_map[name] = uv
        metadata = json.loads(simulated.uns['scvi_latent_batch_json'])
        for ct in celltypes:
            idx = np.flatnonzero(types == ct)
            Xct = as_dense(simulated.X[idx]).astype(np.float32)
            y = (batch[idx] == 'B').astype(int)
            aucs = cross_val_score(
                make_pipeline(StandardScaler(), LogisticRegression(
                    C=0.1, solver='liblinear', max_iter=1000, random_state=42)),
                Xct, y, scoring='roc_auc', cv=cv, n_jobs=1)
            m = cohort_type == ct
            sil = silhouette_score(simpc[m], (cohort_batch[m] == 'B').astype(int),
                                   sample_size=min(1200, int(m.sum())), random_state=42)
            rows.append({
                'strength': strength, 'cell_type': ct,
                'batch_AUROC': float(aucs.mean()),
                'batch_AUROC_sd': float(aucs.std(ddof=1)),
                'batch_silhouette': float(sil),
                'decoder_curvature': metadata['mean_decoder_curvature_B'],
                'decoder_ratio_clip_rate': metadata['ratio_clip_rate_B'],
                'clean_celltype_kNN_accuracy_B': float(bio_baseline),
                'distorted_celltype_kNN_accuracy_B': float(bio_distorted),
            })
        del simulated

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / 'scvi_latent_metrics.csv', index=False)
    print('\n=== scVI nonlinear batch QC ===', flush=True)
    print(metrics.round(4).to_string(index=False), flush=True)
    fig, axes = plt.subplots(1, len(uv_map), figsize=(4.8 * len(uv_map), 4.5), sharex=True, sharey=True)
    for ax, (name, uv) in zip(np.atleast_1d(axes), uv_map.items()):
        for b, color in [('A', '#467fb8'), ('B', '#dc6661')]:
            m = cohort_batch == b
            ax.scatter(uv[m, 0], uv[m, 1], s=4, alpha=.65,
                       color=color, lw=0, label=f'Batch {b}')
        ax.set_title(name.replace('_', ' '), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figdir / 'shared_clean_reference_scvi_umaps.png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('\nResults:', out, flush=True)

if __name__ == '__main__':
    main()
