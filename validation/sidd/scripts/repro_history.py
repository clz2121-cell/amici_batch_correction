"""Inspect old and new histories without guessing the validation metric column."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
paths=[ROOT/'results/carly_batch_baseline_pilot', ROOT/'results/repro_ablation', ROOT/'results/scvi_latent_batch_induction/amici_results/clean_matched',ROOT/'results/carly_pc1_amici_trial/shift_2_seed_0']
rows=[]
for base in paths:
    for p in sorted(base.rglob('history.csv')):
        d=pd.read_csv(p); c=[c for c in d.columns if c.lower().startswith('elbo_validation')]
        if not c:
            print('No elbo_validation column:',p.relative_to(ROOT),'columns:',list(d.columns));continue
        v=pd.to_numeric(d[c[0]],errors='coerce').dropna()
        if len(v): rows.append(dict(run=str(p.parent.relative_to(ROOT)),validation_records=len(v),best_val=float(v.min()),best_record=int(np.argmin(v.to_numpy()))+1,final_val=float(v.iloc[-1])))
out=pd.DataFrame(rows)
if out.empty: print('No matching history.csv files; inspect model run directories for the recorded history filenames.')
else:
    print(out.round(6).to_string(index=False)); dest=ROOT/'results/repro_history.csv'; out.to_csv(dest,index=False);print('Saved',dest)
