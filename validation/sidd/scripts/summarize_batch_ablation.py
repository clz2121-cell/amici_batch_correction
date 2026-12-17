#!/usr/bin/env python3
"""Paired-seed AMICI ablation summary: clean vs one distortion dataset."""
import argparse
from pathlib import Path
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('--distortion',choices=['pc1','sigma1'],required=True)
p.add_argument('--seeds',type=int,nargs='+',default=[21,42,99])
a=p.parse_args()
root=Path(__file__).resolve().parents[1]/'results/carly_batch_ablation_v2'
variants=['standard','baseline_only','center_only','idea1']
rows=[]
missing=[]
for v in variants:
    for dataset in ('clean',a.distortion):
        for seed in a.seeds:
            f = root/v/dataset/f'seed_{seed}'/'interaction_AP.csv'
            if v == 'idea1' and dataset in ('clean', 'pc1'):
                f = root.parent/'carly_batch_baseline_pilot'/dataset/f'seed_{seed}'/'interaction_AP.csv'
            if not f.exists():
                missing.append(str(f));continue
            t=pd.read_csv(f)
            t=t[['task','scope','AP']].copy()
            t['variant']=v;t['dataset']=dataset;t['seed']=seed
            rows.append(t)
if not rows:
    raise SystemExit('No interaction_AP.csv found. Run the models first.')
df=pd.concat(rows,ignore_index=True)
# Only truly paired observations are counted; NaN positive-less interaction_3 omitted.
paired=df.pivot_table(index=['variant','seed','task','scope'],columns='dataset',values='AP',aggfunc='first')
if 'clean' not in paired or a.distortion not in paired:
    raise SystemExit('Need both clean and distorted runs to calculate AP change.')
paired=paired.dropna(subset=['clean',a.distortion]).reset_index()
paired['delta']=paired[a.distortion]-paired['clean']
metrics=['gene/interaction_1','gene/interaction_2','gene/pooled','sender_geometric/pooled','receiver_pooled_test/pooled']
paired['metric']=paired['task']+'/'+paired['scope']
paired=paired[paired['metric'].isin(metrics)].copy()
summary=paired.groupby(['variant','metric']).agg(
    n_paired_seeds=('delta','count'),
    clean_AP=('clean','mean'),distorted_AP=(a.distortion,'mean'),
    mean_delta=('delta','mean'),sd_delta=('delta','std'),
).reset_index().round(4)
print('\n=== PAIRED SEED SUMMARY (higher AP is better) ===')
print(summary.to_string(index=False))

# Baseline reference computed on same seed and metric.
ref=paired[paired.variant=='standard'][['seed','metric','delta']].rename(columns={'delta':'standard_delta'})
did=paired.merge(ref,on=['seed','metric'],how='inner')
did['delta_vs_standard']=did['delta']-did['standard_delta']
comp=did.groupby(['variant','metric']).agg(
    n_seeds=('delta_vs_standard','count'),
    improvement_in_resilience=('delta_vs_standard','mean'),
    sd=('delta_vs_standard','std'),
).reset_index().round(4)
print('\n=== DIFFERENCE-IN-DIFFERENCES VS STANDARD AMICI ===')
print('Positive values mean a smaller decline (or greater increase) under distortion relative to standard AMICI.')
print('A model can still have poor absolute AP; check the summary above.')
print(comp.to_string(index=False))

# Absolute distorted AP comparison vs standard same seed.
base=paired[paired.variant=='standard'][['seed','metric',a.distortion]].rename(columns={a.distortion:'standard_distorted_AP'})
abs_comparison=paired.merge(base,on=['seed','metric'],how='inner')
abs_comparison['absolute_AP_gain_vs_standard']=abs_comparison[a.distortion]-abs_comparison['standard_distorted_AP']
abs_summary=abs_comparison.groupby(['variant','metric']).agg(
    n_seeds=('absolute_AP_gain_vs_standard','count'),
    mean_absolute_AP_gain=('absolute_AP_gain_vs_standard','mean'),
    sd=('absolute_AP_gain_vs_standard','std'),
).reset_index().round(4)
print('\n=== ABSOLUTE DISTORTED AP GAIN VS STANDARD AMICI ===')
print(abs_summary.to_string(index=False))

out=root/'comparisons';out.mkdir(parents=True,exist_ok=True)
paired.to_csv(out/f'paired_{a.distortion}.csv',index=False)
summary.to_csv(out/f'summary_{a.distortion}.csv',index=False)
comp.to_csv(out/f'diff_in_diff_{a.distortion}.csv',index=False)
abs_summary.to_csv(out/f'absolute_vs_standard_{a.distortion}.csv',index=False)
if missing:
    print(f'\nWARNING: {len(missing)} model-condition-seed files missing; results are PARTIAL.')
    for x in missing[:20]: print('  MISSING',x)
else:
    print('\nAll requested model-condition-seed AP files found.')
print('\nSaved tables to',out)
