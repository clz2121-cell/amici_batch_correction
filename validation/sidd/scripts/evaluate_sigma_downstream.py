#!/usr/bin/env python3
"""Evaluate AMICI sender and receiver recovery across an existing sigma sweep.

Use with the *existing* AMICI batch-effects repo on the Linux GPU VM.
No models are trained or modified; only new downstream evaluation outputs are written.
Matches the scoring definitions in notebooks/05_clean_vs_distorted_benchmarks.ipynb:
  sender edge score   = maximum attention over 10 heads for each receiver-neighbor edge
  receiver cell score = maximum attention over heads AND neighbors
  labels              = the same Stage-1 held-out sender and receiver ground truth
  scope for sender/receiver per interaction = receiver cell type (as in old notebook)
  AP                  = sklearn average_precision_score, not trapezoidal PR area.

Commands:
  python scripts/evaluate_sigma_downstream.py preview-gene
  python scripts/evaluate_sigma_downstream.py score-one --condition clean --seed 42
  python scripts/evaluate_sigma_downstream.py score-one --condition sigma --sigma 1 --seed 42
  python scripts/evaluate_sigma_downstream.py sweep
  python scripts/evaluate_sigma_downstream.py summarize
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('WANDB_MODE', 'disabled')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
SRC = ROOT / 'src'
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from sigma_amici_sweep import (
    SIGMAS, SEEDS, BASE, CLEAN_OUT, OUT as SIGMA_OUT,
    baseline_check, selected_heads, dataset_path, run_dir,
    tag, clean_run_dir,
)
from amici_batch_effects.benchmarks import ap_and_curve

DEST = SIGMA_OUT / 'downstream_attention'


def conditions():
    yield ('clean', None)
    for sigma in SIGMAS:
        yield ('sigma', float(sigma))


def condition_key(condition, sigma):
    return 'clean' if condition == 'clean' else f'sigma_{tag(sigma)}'


def single_dir(condition, sigma, seed):
    return DEST / condition_key(condition, sigma) / f'seed_{seed}'


def check_data_inputs():
    """Read fixed split/labels, including A/B receiver assignments."""
    import anndata as ad
    cfg, clean, splits, source = baseline_check()
    interactions = json.loads((BASE / 'manifests/interactions.json').read_text())
    labels = {}
    for task, name in [('sender', 'sender_labels.csv.gz'), ('receiver', 'receiver_labels.csv')]:
        fp = BASE / 'ground_truth' / name
        if not fp.is_file():
            raise FileNotFoundError(f'Missing {name}; transfer full clean_baseline/ground_truth from Mac')
        labels[task] = pd.read_csv(fp, dtype={'cell_idx': str, 'neighbor_idx': str})
        keys = ['cell_idx', 'neighbor_idx'] if task == 'sender' else ['cell_idx']
        if labels[task].duplicated(keys).any():
            raise ValueError(f'Duplicate {task} ground-truth candidates')
        assert set(labels[task]['class'].dropna().unique()) <= {0,1}
    assignment_file = SIGMA_OUT / 'assignment.csv'
    assignment = pd.read_csv(assignment_file, dtype={'cell_id': str})
    np.testing.assert_array_equal(assignment.cell_id.to_numpy(), clean.obs_names.to_numpy(dtype=str))
    batch = assignment.set_index('cell_id')['technical_batch']
    test_idx = np.flatnonzero(splits['split'].to_numpy() == 'test')
    assert len(test_idx) == 3455
    test_ids = clean.obs_names.to_numpy(dtype=str)[test_idx]
    assert set(test_ids).issubset(set(labels['receiver']['cell_idx'])), 'Missing held-out receiver labels'
    return clean, interactions, labels, batch, test_idx, test_ids


def score_one(condition, sigma, seed):
    import anndata as ad
    import torch
    from amici import AMICI

    if seed not in SEEDS:
        raise ValueError(f'Seed must be in {SEEDS}')
    if condition == 'clean':
        if sigma is not None:
            raise ValueError('Do not pass --sigma for untouched clean')
        data_path = ROOT / 'data/raw/breast_cancer_42.h5ad'
        model_path = clean_run_dir(selected_heads(), seed) / 'model'
    else:
        if sigma not in SIGMAS:
            raise ValueError(f'Sigma must be among {SIGMAS}')
        data_path = dataset_path(sigma)
        model_path = run_dir(sigma, seed) / 'model'

    result_dir = single_dir(condition, sigma, seed)
    outfile = result_dir / 'attention_AP.csv'
    if outfile.exists():
        prev = pd.read_csv(outfile)
        expected = 2 * 3 * (1 + len(json.loads((BASE / 'manifests/interactions.json').read_text())))
        assert len(prev) == expected and set(prev['task']) == {'sender','receiver'}, (outfile, len(prev))
        assert set(prev['seed']) == {seed}
        print('SKIP already scored:', outfile, flush=True)
        return
    if not (model_path / 'model.pt').exists():
        raise FileNotFoundError(f'Missing trained checkpoint: {model_path}')
    if not data_path.exists():
        raise FileNotFoundError(f'Missing expression dataset: {data_path}')

    clean, interactions, labels, batch, test_idx, test_ids = check_data_inputs()
    adata = ad.read_h5ad(data_path)
    np.testing.assert_array_equal(adata.obs_names, clean.obs_names)
    np.testing.assert_array_equal(adata.var_names, clean.var_names)
    assert adata.shape == (38845,500)
    torch.set_num_threads(2)
    AMICI.setup_anndata(adata, labels_key='cell_type', coord_obsm_key='spatial', n_neighbors=50)
    model = AMICI.load(model_path, adata=adata, accelerator='cpu', device='auto')
    model.module.eval()
    print(f'ATTENTION {condition} sigma={sigma} seed={seed} heads={selected_heads()}', flush=True)
    with torch.inference_mode():
        patterns = model.get_attention_patterns(adata, indices=test_idx,
                                                batch_size=128, prog_bar=False)
    raw = patterns._attention_patterns_df
    cols = [f'neighbor_{i}' for i in range(50)]
    absent = [c for c in cols if c not in raw.columns]
    if absent:
        raise AssertionError(f'Missing attention columns: {absent[:3]}')
    weights = []
    for head in range(selected_heads()):
        one = raw.loc[raw['head'].astype(int) == head]
        if one['cell_idx'].duplicated().any():
            raise AssertionError(f'Duplicated attention rows for head {head}')
        one = one.set_index('cell_idx').loc[test_ids, cols].to_numpy(dtype=float)
        weights.append(one)
    attention = np.stack(weights, axis=1)
    assert attention.shape == (3455, selected_heads(), 50)
    assert np.isfinite(attention).all()
    maximum = attention.max(axis=1)  # cells x 50 neighbors, max across heads

    nn_idx = np.asarray(adata.obsm['_nn_idx'])[test_idx]
    nn_dist = np.asarray(adata.obsm['_nn_dist'])[test_idx]
    assert nn_idx.shape == nn_dist.shape == (3455,50)
    names = adata.obs_names.to_numpy(dtype=str)
    types = adata.obs['cell_type'].astype(str).to_numpy()
    sender = pd.DataFrame({
        'cell_idx': np.repeat(test_ids, 50),
        'neighbor_idx': names[nn_idx.ravel()],
        'score': maximum.ravel(),
        'receiver': np.repeat(types[test_idx],50),
        'sender': types[nn_idx.ravel()],
        'distance': nn_dist.ravel(),
    })
    sender = sender.merge(labels['sender'][['cell_idx','neighbor_idx','class']],
                          on=['cell_idx','neighbor_idx'], how='inner', validate='one_to_one')
    if len(sender) != len(test_idx)*50:
        raise ValueError('Sender labels not aligned to the exact held-out 50-neighbor candidates')
    # Ground-truth positive edges are determined by rule cell types + spatial radius,
    # exactly as in the original clean-vs-distorted notebook.
    expected = np.zeros(len(sender),dtype=bool)
    for rule in interactions.values():
        expected |= ((sender['receiver'] == rule['receiver']) &
                     (sender['sender'] == rule['sender']) &
                     (sender['distance'] <= rule['length_scale'])).to_numpy()
    np.testing.assert_array_equal(sender['class'].to_numpy(dtype=bool), expected)
    sender['batch'] = sender['cell_idx'].map(batch)
    assert sender['batch'].notna().all()

    receiver = pd.DataFrame({
        'cell_idx': test_ids,
        'score': maximum.max(axis=1),
        'receiver': types[test_idx],
    })
    receiver = receiver.merge(labels['receiver'][['cell_idx','class']],
                              on='cell_idx', how='inner', validate='one_to_one')
    if len(receiver) != len(test_idx):
        raise ValueError('Receiver labels not aligned to exact held-out cells')
    expected_recv = np.zeros(len(receiver), dtype=bool)
    subtype = adata.obs['subtype'].astype(str).to_numpy()[test_idx]
    for rule in interactions.values():
        expected_recv |= subtype == str(rule['interaction_subtype'])
    np.testing.assert_array_equal(receiver['class'].to_numpy(dtype=bool), expected_recv)
    receiver['batch'] = receiver['cell_idx'].map(batch)
    assert receiver['batch'].notna().all()

    rows = []
    for task, table in [('sender', sender), ('receiver', receiver)]:
        for b in ['all','A','B']:
            st = table if b == 'all' else table.loc[table['batch']==b]
            for scope in ['pooled',*interactions.keys()]:
                # For attention tasks, 'interaction_1' = candidate receivers of
                # that pair's RECEIVER TYPE, matching the original notebook.
                subset = st if scope == 'pooled' else st.loc[
                    st['receiver'] == interactions[scope]['receiver']]
                metrics, _ = ap_and_curve(subset)
                rows.append({
                    'condition': 'clean' if condition=='clean' else ('poisson0' if sigma==0 else 'distorted'),
                    'sigma': np.nan if condition=='clean' else sigma,
                    'seed': seed, 'heads': selected_heads(), 'task': task,
                    'batch':b, 'scope':scope, **metrics,
                })
    result_dir.mkdir(parents=True,exist_ok=True)
    tmpfile = outfile.with_suffix('.csv.tmp')
    pd.DataFrame(rows).to_csv(tmpfile,index=False)
    tmpfile.replace(outfile)
    print('SCORED',condition,sigma,seed,
          pd.DataFrame(rows).query("batch == 'all' and scope == 'pooled'")[['task','average_precision']].to_string(index=False),
          flush=True)


def plot_metric_group(data, task, scopes, path, interactions, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.8))
    palette = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for i,scope in enumerate(scopes):
        d=data.loc[(data.task==task)&(data.scope==scope)&(data.batch=='all')]
        clean=d[d.condition=='clean']
        other=d[d.condition!='clean'].sort_values('sigma')
        if clean.empty or not np.isfinite(clean.iloc[0]['mean']):
            continue
        label = 'Pooled' if scope=='pooled' else f"{interactions[scope]['sender']} → {interactions[scope]['receiver']}"
        color=palette[i%len(palette)]
        ax.axhline(float(clean.iloc[0]['mean']),linestyle='--',color=color,alpha=.75)
        ax.errorbar(other['sigma'].to_numpy(dtype=float),other['mean'].to_numpy(dtype=float),
                    yerr=other['std'].fillna(0).to_numpy(dtype=float),color=color,
                    marker='o',capsize=3,label=label)
    ax.set(xlabel='Log-normal σ (0 = Poisson-only control)',
           ylabel='Held-out average precision',title=title,ylim=(0,1))
    ax.set_xticks(list(SIGMAS))
    ax.legend(loc='best',fontsize=9)
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(path,dpi=200,bbox_inches='tight')
    plt.close(fig)


def preview_gene():
    data_path=SIGMA_OUT/'gene_AP_summary.csv'
    if not data_path.is_file():
        raise FileNotFoundError('First run: python scripts/sigma_amici_sweep.py score')
    df=pd.read_csv(data_path)
    df['dataset'] = df.apply(lambda r: 'Clean' if r.condition=='clean' else
                             ('Poisson 0' if r.condition=='poisson0' else f'Sigma {r.sigma:g}'),axis=1)
    print('Interaction-specific GENE identification AP, three-seed means:')
    print(df.pivot(index='dataset',columns='scope',values='mean').round(4).to_string())
    interactions=json.loads((BASE/'manifests/interactions.json').read_text())
    DEST.mkdir(parents=True,exist_ok=True)
    plot_metric_group(df.assign(task='gene',batch='all'), 'gene',list(interactions),
                      DEST/'gene_AP_by_interaction.png',interactions,'Gene identification AP by interaction')
    print('Saved gene AP figure:',DEST/'gene_AP_by_interaction.png')


def summarize():
    interactions=json.loads((BASE/'manifests/interactions.json').read_text())
    files = [single_dir(cond,sigma,seed)/'attention_AP.csv'
             for cond,sigma in conditions() for seed in SEEDS]
    missing=[str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} scored models, e.g. {missing[:2]}')
    df=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    expected_n=18*2*3*(1+len(interactions))
    if len(df)!=expected_n:
        raise ValueError(f'Unexpected score count {len(df)} vs {expected_n}')
    assert not df.duplicated(['condition','sigma','seed','task','batch','scope']).any()
    # Compare identical candidate counts, labels and prevalence across all conditions.
    for _,group in df.groupby(['task','batch','scope']):
        for col in ['n_candidates','n_positive']:
            if group[col].nunique()!=1:
                raise ValueError(f'Changed {col} in {group.iloc[0][["task","batch","scope"]].to_dict()}')
    df.to_csv(DEST/'attention_AP_all.csv',index=False)
    dims=['task','batch','scope','condition','sigma']
    summary=(df.groupby(dims,dropna=False)['average_precision']
             .agg(['mean','std','count']).reset_index())
    summary.to_csv(DEST/'attention_AP_summary.csv',index=False)
    clean=df.loc[df['condition']=='clean'].set_index(['seed','task','batch','scope'])['average_precision']
    zero=df.loc[df['condition']=='poisson0'].set_index(['seed','task','batch','scope'])['average_precision']
    deltas=[]
    for row in df.loc[df.condition!='clean'].itertuples(index=False):
        key=(row.seed,row.task,row.batch,row.scope)
        base=clean.loc[key]
        control=zero.loc[key]
        deltas.append(dict(seed=row.seed,task=row.task,batch=row.batch,scope=row.scope,
                           condition=row.condition,sigma=row.sigma,ap=row.average_precision,
                           clean_ap=base,poisson0_ap=control,
                           delta_vs_clean=(row.average_precision-base),
                           delta_vs_poisson0=(row.average_precision-control)))
    paired=pd.DataFrame(deltas)
    paired.to_csv(DEST/'attention_AP_paired_changes.csv',index=False)
    by_delta=(paired.groupby(['task','batch','scope','sigma'],dropna=False)[
        ['delta_vs_clean','delta_vs_poisson0']].agg(['mean','std']))
    by_delta.columns=['_'.join(x) for x in by_delta.columns]
    by_delta.reset_index().to_csv(DEST/'attention_AP_paired_summary.csv',index=False)
    plot_metric_group(summary,'sender',['pooled'],DEST/'sender_AP_pooled.png',interactions,
                      'Pooled sender-edge AP vs technical distortion')
    plot_metric_group(summary,'receiver',['pooled'],DEST/'receiver_AP_pooled.png',interactions,
                      'Pooled receiver-cell AP vs technical distortion')
    plot_metric_group(summary,'sender',list(interactions),DEST/'sender_AP_by_interaction.png',interactions,
                      'Sender-edge AP, conditioned on receiver cell type')
    plot_metric_group(summary,'receiver',list(interactions),DEST/'receiver_AP_by_interaction.png',interactions,
                      'Receiver-cell AP by interaction receiver type')
    print('\nMean held-out AP (all receiver batches), 3 training seeds:')
    display=summary[(summary.batch=='all') & ((summary.scope=='pooled')|
                     ((summary.task=='sender')&(summary.scope!='pooled')))]
    for task in ['sender','receiver']:
        part=summary[(summary.batch=='all')&(summary.task==task)]
        print('\n'+task.upper())
        print(part.pivot_table(index=['condition','sigma'],columns='scope',values='mean',dropna=False).round(4).to_string())
    print('\nSaved to:',DEST,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('preview-gene')
    score=sub.add_parser('score-one')
    score.add_argument('--condition',required=True,choices=['clean','sigma'])
    score.add_argument('--sigma',type=float)
    score.add_argument('--seed',type=int,required=True)
    sub.add_parser('sweep')
    sub.add_parser('summarize')
    args=p.parse_args()
    if args.command=='preview-gene':
        preview_gene()
    elif args.command=='score-one':
        score_one(args.condition,args.sigma,args.seed)
    elif args.command=='sweep':
        for cond,sigma in conditions():
            for seed in SEEDS:
                cmd=[sys.executable,str(Path(__file__).resolve()),'score-one',
                     '--condition',cond,'--seed',str(seed)]
                if cond=='sigma':cmd.extend(['--sigma',str(sigma)])
                print('RUN',' '.join(cmd),flush=True)
                subprocess.run(cmd,cwd=ROOT,check=True)
        print('All 18 models scored. Run: python scripts/evaluate_sigma_downstream.py summarize')
    elif args.command=='summarize':
        summarize()

if __name__=='__main__':
    main()
