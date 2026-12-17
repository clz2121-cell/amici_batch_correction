#!/usr/bin/env python3
"""Compare existing Carly idea1 seed-21/42/99 outcomes without retraining."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results/carly_batch_baseline_pilot'

rows=[]
for seed in (21, 42, 99):
    for dataset in ('clean', 'pc1'):
        d=ROOT/dataset/f'seed_{seed}'
        ap_file=d/'interaction_AP.csv'
        recon_file=d/'reconstruction.csv'
        if not ap_file.exists() or not recon_file.exists():
            raise SystemExit(f'Missing {ap_file} or {recon_file}')
        ap=pd.read_csv(ap_file)
        recon=pd.read_csv(recon_file)
        result={'seed':seed,'dataset':dataset}
        for task, scope, name in (
            ('gene','pooled','gene_AP'),
            ('gene','interaction_1','mac_dcis_AP'),
            ('sender_geometric','pooled','sender_AP'),
            ('receiver_pooled_test','pooled','receiver_AP'),
        ):
            vals=ap.loc[(ap.task==task)&(ap.scope==scope),'AP'].to_numpy()
            if len(vals)!=1:
                raise ValueError(f'{ap_file}: expected one {task}/{scope}, got {len(vals)}')
            result[name]=float(vals[0])
        vals=recon.loc[recon.batch=='all']
        result['MSE_to_clean']=float(vals['MSE_to_clean'].iloc[0])
        result['MSE_to_observed']=float(vals['MSE_to_observed'].iloc[0])
        checkpoint=d/'model'/'model.pt'
        result['checkpoint_exists']=checkpoint.exists()
        result['checkpoint_MB']=round(checkpoint.stat().st_size/2**20,1) if checkpoint.exists() else np.nan
        rows.append(result)

df=pd.DataFrame(rows)
print('\n=== IDEA1: SEED DIAGNOSTICS ===')
print(df.round(5).to_string(index=False))
print('\n=== CLEAN SEED 21 vs CLEAN SEEDS 42/99 ===')
clean=df[df.dataset=='clean'].set_index('seed')
for col in ['gene_AP','mac_dcis_AP','sender_AP','receiver_AP','MSE_to_clean']:
    mean_other=clean.loc[[42,99],col].mean()
    print(f'{col:18s} seed21={clean.loc[21,col]:.5f} other_seeds_mean={mean_other:.5f} gap={clean.loc[21,col]-mean_other:+.5f}')

print('\n=== TRAINING HISTORY FILES (IF SAVED) ===')
for seed in (21,42,99):
    for dataset in ('clean','pc1'):
        d=ROOT/dataset/f'seed_{seed}'
        history=list(d.glob('*history*'))+list(d.glob('history_*.csv'))
        if not history:
            print(f'[{dataset} / {seed}] No saved training histories. Original pilot may have omitted them.')
            continue
        for p in set(history):
            try:
                hist=pd.read_csv(p)
                print(f'[{dataset} / {seed}] {p.name}: {len(hist)} records; last row: {hist.iloc[-1].to_dict()}')
            except Exception as exc:
                print(f'[{dataset} / {seed}] {p.name}: could not parse: {exc}')

out=ROOT/'diagnostic_seed21.csv'
df.to_csv(out,index=False)
print('\nSaved',out)
