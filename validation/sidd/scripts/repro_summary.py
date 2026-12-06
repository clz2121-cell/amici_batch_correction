"""Summarize complete matched runs without dropping unfavorable seeds."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'results/repro_ablation'
rows=[]
for f in sorted(base.glob('*/*/seed_*/interaction_AP.csv')):
    d=pd.read_csv(f)
    d['variant']=f.parent.parent.name
    rows.append(d)
assert rows, f'No scored runs under {base}'
d=pd.concat(rows,ignore_index=True)
keys=['dataset','variant','train_seed','task','scope']
assert not d.duplicated(keys).any()
# Avoid accidental comparisons of unequal evaluation candidate sets.
print('=== RUNS PRESENT ===')
print(d.groupby(['dataset','variant']).train_seed.agg(lambda v: ','.join(map(str,sorted(set(v))))).to_string())
main=d[d.scope.eq('pooled') & d.task.isin(['gene','sender_geometric','receiver_pooled_test','sender_distance_only'])].copy()
print('\n=== ABSOLUTE AP (ALL COMPLETED SEEDS; CHECK n_seeds) ===')
summary=main.groupby(['dataset','variant','task']).AP.agg(mean='mean',sd='std',n_seeds='count').round(4)
print(summary.to_string())
clean=main[main.dataset.eq('clean')].drop(columns='dataset').rename(columns={'AP':'clean_AP','n':'clean_n','positives':'clean_positives'})
p=main[~main.dataset.eq('clean')].merge(clean[['variant','train_seed','task','scope','clean_AP','clean_n','clean_positives']],on=['variant','train_seed','task','scope'],validate='many_to_one')
assert (p.n==p.clean_n).all() and (p.positives==p.clean_positives).all()
p['delta']=p.AP-p.clean_AP
control=p[p.variant.eq('off')][['dataset','train_seed','task','scope','AP','delta']].rename(columns={'AP':'off_AP','delta':'off_delta'})
q=p.merge(control,on=['dataset','train_seed','task','scope'],validate='many_to_one')
q['absolute_gain']=q.AP-q.off_AP
q['robustness_gain']=q.delta-q.off_delta
print('\n=== MATCHED EFFECTS (each seed) ===')
print(q[['dataset','variant','train_seed','task','clean_AP','AP','delta','absolute_gain','robustness_gain']].round(4).to_string(index=False))
print('\n=== MATCHED EFFECTS (MEAN ± SD) ===')
s=q.groupby(['dataset','variant','task'])[['delta','absolute_gain','robustness_gain']].agg(['mean','std','count']).round(4)
print(s.to_string())
# Absolute clean performance and distortion performance on exactly the same paired seed set.
matched=q.groupby(['dataset','variant','task'])[['clean_AP','AP','off_AP','absolute_gain','robustness_gain']].agg(['mean','std','count']).round(4)
print('\n=== MATCHED ABSOLUTE PERFORMANCE (common completed seeds) ===')
print(matched.to_string()); matched.to_csv(base/'matched_absolute.csv')
d.to_csv(base/'all_scores.csv',index=False); summary.to_csv(base/'absolute_AP.csv'); q.to_csv(base/'paired_effects.csv',index=False);s.to_csv(base/'paired_summary.csv')
