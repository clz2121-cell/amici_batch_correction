"""Validate executed notebooks, saved predictions, metrics, provenance and artifact hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil

import anndata as ad
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/clean_baseline'
parser = argparse.ArgumentParser()
parser.add_argument('--finalize', action='store_true', help='Freeze artifact hashes after notebook execution logs close.')
args = parser.parse_args()


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


cfg = json.loads((ROOT / 'configs/clean_baseline.json').read_text())
manifest = json.loads((OUT / 'manifests/dataset_manifest.json').read_text())
assert digest(ROOT / cfg['dataset']) == cfg['dataset_sha256']
assert digest(Path(cfg['dataset_source'])) == cfg['dataset_sha256']
assert not subprocess.check_output(['git', '-C', str(ROOT / 'external/amici'), 'status', '--porcelain'], text=True).strip()
assert subprocess.check_output(['git', '-C', str(ROOT / 'external/amici'), 'rev-parse', 'HEAD'], text=True).strip() == cfg['amici_commit']
notebook_paths = [ROOT / 'notebooks' / f'{name}.ipynb' for name in ['00_dataset_setup', '01_clean_baseline']]
for path in notebook_paths:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    cells = [c for c in notebook.cells if c.cell_type == 'code']
    assert all(c.execution_count is not None for c in cells), path
    assert [c.execution_count for c in cells] == list(range(1, len(cells) + 1)), path
    assert not any(o.output_type == 'error' for c in cells for o in c.outputs), path

adata = ad.read_h5ad(ROOT / cfg['dataset'])
splits = pd.read_csv(OUT / 'manifests/splits.csv')
assert digest(OUT / 'manifests/splits.csv') == manifest['splits_sha256']
np.testing.assert_array_equal(splits.cell_id, adata.obs_names)
assert splits.split.value_counts().to_dict() == {'train': 31851, 'validation': 3539, 'test': 3455}
test_ids = splits.loc[splits.split == 'test', 'cell_id'].to_numpy()
for name, expected in manifest['ground_truth_sha256'].items():
    assert digest(OUT / 'ground_truth' / name) == expected, name
predictions = np.load(OUT / 'predictions/heldout_expression.npz', allow_pickle=False)
np.testing.assert_array_equal(predictions['cell_ids'], test_ids)
np.testing.assert_array_equal(predictions['genes'], adata.var_names)
np.testing.assert_array_equal(predictions['observed'], adata[test_ids].X.toarray())
assert np.isfinite(predictions['prediction']).all()
expression = json.loads((OUT / 'metrics/heldout_expression.json').read_text())
np.testing.assert_allclose(expression['mse'], np.mean((predictions['prediction'] - predictions['observed'])**2), rtol=1e-6)
baseline_prediction = np.zeros_like(predictions['observed'])
for ct in adata.obs.cell_type.cat.categories:
    fitting = (adata.obs.cell_type == ct) & (adata.obs.train_test_split == 'train')
    profile = np.asarray(adata[fitting].X.mean(axis=0)).ravel()
    baseline_prediction[adata[test_ids].obs.cell_type.to_numpy() == ct] = profile
assert baseline_prediction.shape == predictions['observed'].shape
np.testing.assert_allclose(expression['empirical_type_profile_mse'], np.mean((predictions['observed']-baseline_prediction)**2),rtol=2e-5)
# AMICI's unit-variance Gaussian NLL omits the normalizing constant.
np.testing.assert_allclose(expression['reconstruction_loss'], expression['mse'] * adata.n_vars / 2, rtol=2e-5)

metrics = pd.read_csv(OUT / 'metrics/average_precision.csv')
interactions = json.loads((OUT / 'manifests/interactions.json').read_text())
assert len(metrics) == 12
for task, file in [('gene', 'gene_scores.csv'), ('sender', 'sender_scores.csv.gz'), ('receiver', 'receiver_scores.csv')]:
    table = pd.read_csv(OUT / 'predictions' / file, dtype={'cell_idx':str,'neighbor_idx':str})
    assert np.isfinite(table.score).all()
    if task != 'gene':
        assert set(table.cell_idx) == set(test_ids)
    if task == 'gene':
        assert not table.duplicated(['interaction', 'gene']).any()
        assert len(table) == 1500
    if task == 'sender':
        assert not table.duplicated(['cell_idx', 'neighbor_idx']).any()
        assert len(table) == 3455 * 50
        assert (table.groupby('cell_idx').size() == 50).all()
        receivers = adata.obs_names.get_indexer(table.cell_idx)
        senders = adata.obs_names.get_indexer(table.neighbor_idx)
        assert (receivers >= 0).all() and (senders >= 0).all()
        distance = np.linalg.norm(adata.obsm['spatial'][receivers] - adata.obsm['spatial'][senders], axis=1)
        np.testing.assert_allclose(table.distance, distance, atol=1e-9)
        expected = np.zeros(len(table), dtype=bool)
        for rule in interactions.values():
            expected |= ((table.receiver == rule['receiver']) & (table.sender == rule['sender']) & (distance <= rule['length_scale'])).to_numpy()
        np.testing.assert_array_equal(table['class'].astype(bool), expected)
    for _, row in metrics.loc[metrics.task == task].iterrows():
        subset = table if row.scope == 'pooled' else (
            table.loc[table.interaction == row.scope] if task == 'gene'
            else table.loc[table.receiver == interactions[row.scope]['receiver']])
        assert len(subset) == row.n_candidates
        assert subset['class'].sum() == row.n_positive
        np.testing.assert_allclose(row.prevalence, subset['class'].mean())
        curve = pd.read_csv(OUT / 'metrics' / f'pr_{task}_{row.scope}.csv')
        if subset['class'].sum() == 0:
            assert row.status == 'undefined_no_positive_labels' and pd.isna(row.average_precision)
            assert curve.empty
            continue
        assert row.status == 'valid'
        np.testing.assert_allclose(row.average_precision, average_precision_score(subset['class'], subset.score), rtol=1e-12)
        precision, recall, thresholds = precision_recall_curve(subset['class'], subset.score)
        np.testing.assert_allclose(curve.precision, precision)
        np.testing.assert_allclose(curve.recall, recall)
        np.testing.assert_allclose(curve.threshold.iloc[:-1], thresholds)

heads = pd.read_csv(OUT / 'metrics/validation_head_selection.csv')
lengths = pd.read_csv(OUT / 'predictions/length_scales_all_heads.csv.gz')
length_summary = pd.read_csv(OUT / 'metrics/length_scale_summary.csv')
for _, row in length_summary.iterrows():
    selected = heads.loc[heads.interaction == row.interaction].sort_values('validation_explained_variance', ascending=False).iloc[0]['head']
    assert selected == row.selected_head
    values = lengths.loc[(lengths.interaction == row.interaction) & lengths.selected_head, 'length_scale'].to_numpy()
    assert len(values) == row.n_sender_cells and np.isfinite(values).all()
    np.testing.assert_allclose(row.median_length_scale, np.median(values))
    np.testing.assert_allclose(row.absolute_median_error, abs(np.median(values) - row.ground_truth_radius))

for name in ['checkpoints/amici/model.pt', 'checkpoints/terminal.ckpt', 'metrics/loss_history.csv']:
    assert (OUT / name).stat().st_size > 0
for name in ['expression_distributions', 'spatial_cell_types', 'expression_umap_cell_types', 'training_losses', 'heldout_precision_recall', 'length_scales']:
    for suffix in ['png', 'svg']:
        assert (OUT / 'figures' / f'{name}.{suffix}').stat().st_size > 0

artifact_path = OUT / 'manifests/artifact_manifest.json'
if args.finalize:
    shutil.copyfile(OUT / 'manifests/dataset_manifest.json', ROOT / 'configs/dataset_provenance.json')
    files = {str(p.relative_to(OUT)): {'sha256': digest(p), 'bytes': p.stat().st_size}
             for p in sorted(OUT.rglob('*')) if p.is_file() and p != artifact_path}
    final = {'amici_commit': cfg['amici_commit'], 'config_sha256': digest(ROOT / 'configs/clean_baseline.json'),
             'notebook_sha256': {str(p.relative_to(ROOT)): digest(p) for p in notebook_paths},
             'requirements_sha256': digest(ROOT / 'requirements.lock.txt'), 'files': files}
    artifact_path.write_text(json.dumps(final, indent=2) + '\n')
assert digest(ROOT / 'configs/dataset_provenance.json') == digest(OUT / 'manifests/dataset_manifest.json')
artifacts = json.loads(artifact_path.read_text())
for name, record in artifacts['files'].items():
    assert (OUT / name).stat().st_size == record['bytes'], name
    assert digest(OUT / name) == record['sha256'], name
print('PASS: both notebooks executed; splits, predictions, all 12 AP/PR results, length-scale selection and artifact hashes verified.')
print(metrics.loc[metrics.scope == 'pooled', ['task', 'n_candidates', 'n_positive', 'prevalence', 'average_precision']].to_string(index=False))
