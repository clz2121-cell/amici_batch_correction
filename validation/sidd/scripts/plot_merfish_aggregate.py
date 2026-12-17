from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--csv', type=Path, default=Path('results/merfish_real/residual_ablation_all_seeds.csv'))
p.add_argument('--out', type=Path, default=Path('results/merfish_real/figures/aggregated_three_seed_metrics.png'))
a = p.parse_args()
d = pd.read_csv(a.csv)
# Original AMICI appears in both paired-run folders; retain it only once.
d = d[((d.model == 'amici') & (d.variant == 'full')) | (d.model == 'amicibatch')].copy()
d['method'] = np.where(d.model == 'amici', 'AMICI', np.where(d.variant == 'no_residual', 'Baseline + neighbor', 'Full AMICIBatch'))
methods = ['AMICI', 'Baseline + neighbor', 'Full AMICIBatch']
colors = ['#2779BD', '#E98B3B', '#25877F']
metrics = [('mse','all','Test MSE ↓',0.30,lambda x:f'{x:.4f}'), ('spearman','8_vs_9','Spearman ρ ↑',1.0,lambda x:f'{x:.3f}'), ('top10_overlap_fraction','8_vs_9','Top-10 overlap ↑',1.0,lambda x:f'{100*x:.1f}%')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#23364A','xtick.color':'#23364A','ytick.color':'#23364A','text.color':'#23364A'})
fig, axes = plt.subplots(1,3,figsize=(12.5,4.3))
for ax,(metric,section,title,ylim,fmt) in zip(axes,metrics):
    z = d[(d.metric==metric)&(d.section==section)].pivot(index='train_seed',columns='method',values='value').reindex(columns=methods)
    assert list(z.index)==[22,38,42] and not z.isna().any().any(), (metric,z)
    m,s=z.mean(),z.std(ddof=1)
    print(title, '\n',pd.DataFrame({'mean':m,'sd':s}).to_string())
    ax.bar(range(3),m,yerr=s,color=colors,width=.61,capsize=4,error_kw={'elinewidth':1.4,'capthick':1.3},alpha=.9,zorder=3)
    for i,method in enumerate(methods):
        vals=z[method].to_numpy()
        ax.scatter(i+np.array([-.12,0,.12]), vals,s=20,color='white',edgecolor='#243849',linewidth=.7,zorder=4)
        ax.text(i,m[method]+s[method]+ylim*.025,fmt(m[method]),ha='center',va='bottom',fontsize=11,fontweight='bold')
    ax.set_title(title,fontsize=15,fontweight='bold',pad=12)
    ax.set_ylim(0,ylim*1.05); ax.set_xticks([]); ax.set_xlim(-.55,2.55)
    ax.grid(axis='y',alpha=.2,zorder=0); ax.set_axisbelow(True)
    if metric=='top10_overlap_fraction':
        from matplotlib.ticker import PercentFormatter
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines['bottom'].set_visible(False)
from matplotlib.patches import Patch
fig.legend([Patch(facecolor=c) for c in colors],methods,loc='upper center',bbox_to_anchor=(.5,.995),ncol=3,frameon=False,fontsize=12)
fig.text(.5,.035,'Mean ± SD across 3 paired training seeds (22, 38, 42) · dots = individual seeds',ha='center',fontsize=11,color='#526578')
fig.subplots_adjust(left=.065,right=.985,top=.79,bottom=.13,wspace=.35)
a.out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(a.out,dpi=300,bbox_inches='tight',facecolor='white')
fig.savefig(a.out.with_suffix('.svg'),bbox_inches='tight',facecolor='white')
