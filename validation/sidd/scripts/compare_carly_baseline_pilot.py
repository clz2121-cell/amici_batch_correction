#!/usr/bin/env python3
"""Compare Carly AMICIBatch idea1 on clean and Carly PC1-shifted breast-cancer data."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1] / 'results/carly_batch_baseline_pilot'
frames=[]
recon=[]
for condition in ['clean','pc1']:
    p = root / condition / 'seed_42'
    for typ, dst in [('interaction_AP.csv',frames), ('reconstruction.csv',recon)]:
        file=p/typ
        if not file.exists():
            raise SystemExit(f'Missing {file}; finish the pilot first.')
        dst.append(pd.read_csv(file))

ap=pd.concat(frames,ignore_index=True)
piv=ap.pivot_table(index=['task','scope'], columns='dataset', values='AP')
piv['pc1_minus_clean']=piv['pc1']-piv['clean']
print('\n=== CARLY idea1: PC1 vs clean ===')
print(piv.round(4).to_string())
piv.to_csv(root/'paired_idea1_AP.csv')

mse=pd.concat(recon,ignore_index=True)
print('\n=== HELD-OUT MSE ===')
print(mse.round(6).to_string(index=False))
mse.to_csv(root/'all_reconstruction.csv',index=False)

# Manual reference: prior standard-AMICI seed 42 trial, from user's recorded output.
standard = {('gene','interaction_1'):(.9350,.8919),
            ('gene','interaction_2'):(.9720,.9734),
            ('gene','pooled'):(.9446,.9287),
            ('sender_geometric','pooled'):(.1841,.1487),
            ('receiver_pooled_test','pooled'):(.5072,.4111)}
print('\n=== PRIOR STANDARD AMICI (user-recorded seed 42) ===')
print('task/scope                       clean     pc1     pc1-clean')
for (task,scope),(base,pc1) in standard.items():
    print(f'{task}/{scope:<27} {base:.4f}   {pc1:.4f}   {pc1-base:+.4f}')
print('\nCompare PC1-induced AP loss across architectures, not just absolute AP.')
