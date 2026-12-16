"""Figures comparing plain AMICI and Baseline on the clean and induced two-slice datasets.

Run from anywhere:
    python ~/amici_repo/benchmarks/experiments/plot_baseline_comparison.py

    # any other results folder: name the four run folders (relative to --results)
    python plot_baseline_comparison.py --results ~/amici_repo/benchmarks/results_5ct \
        --amici-clean 5ct_twoslice_40 --amici-induced 5ct_twoslice_induced_40 \
        --baseline-clean 5ct_twoslice_baseline_40 --baseline-induced 5ct_twoslice_induced_baseline_40

Chance level per task = share of positives in that task's ground-truth file, read from the clean
AMICI run folder (ground_truth_*.csv). If the file is missing it falls back to the fixed numbers below
(the 3-type dataset's) and says so. --chance g n r sets them by hand.

Reads results_twoslice/<run>/summary.csv (and the *_pr.csv files if present) and writes to
results_twoslice/figures_amicibatch/:
    fig1_auprc_by_task.png        AUPRC per task, 4 runs, chance level marked
    fig2_signal_retained.png      % of each method's own clean above-chance signal kept under the batch effect
    fig3_fit_vs_accuracy.png      test reconstruction loss vs gene AUPRC, clean -> induced, per method
    fig4_pr_curves.png            precision-recall curves per task (skipped if the PR files can't be read)
    comparison_table.csv          every number in the figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(Path.home() / "amici_repo/benchmarks/results_twoslice"))
ap.add_argument("--out", default=None)
ap.add_argument("--amici-clean", default="amici/seed42/clean")
ap.add_argument("--amici-induced", default="amici/seed42/induced")
ap.add_argument("--baseline-clean", default="amici_baseline/seed42/clean")
ap.add_argument("--baseline-induced", default="amici_baseline/seed42/induced")
ap.add_argument("--chance", nargs=3, type=float, default=None, metavar=("GENE", "NEIGHBOR", "RECEIVER"),
                help="chance AUPRC per task (default: computed from the ground-truth files)")
args = ap.parse_args()
RES = Path(args.results)
OUT = Path(args.out) if args.out else RES / "figures_amicibatch"
OUT.mkdir(parents=True, exist_ok=True)

# (method, condition) -> results folder
RUNS = {
    ("AMICI", "clean"): args.amici_clean,
    ("AMICI", "induced"): args.amici_induced,
    ("Baseline", "clean"): args.baseline_clean,
    ("Baseline", "induced"): args.baseline_induced,
}
TASKS = {  # summary column -> (label, PR file, chance AUPRC = positive fraction of the ground truth)
    "AUPRC_gene_task": ("Gene", "amici_gene_task_pr.csv", 0.106),
    "AUPRC_neighbor_interaction_task": ("Neighbor interaction", "amici_neighbor_interaction_task_pr.csv", 0.009),
    "AUPRC_receiver_subtype_task": ("Receiver subtype", "amici_receiver_subtype_task_pr.csv", 0.145),
}
GT_FILES = {"AUPRC_gene_task": "ground_truth_genes.csv",
            "AUPRC_neighbor_interaction_task": "ground_truth_neighbor_interactions.csv",
            "AUPRC_receiver_subtype_task": "ground_truth_receiver_subtypes.csv"}


def chance_level(t, fallback):
    f = RES / RUNS[("AMICI", "clean")] / GT_FILES[t]
    if not f.exists():
        print(f"  chance for {t}: {f.name} not found, using fixed {fallback}")
        return fallback
    return float(pd.read_csv(f, usecols=["class"])["class"].fillna(0).mean())


for i, (t, (lab, prf, ch)) in enumerate(list(TASKS.items())):
    TASKS[t] = (lab, prf, args.chance[i] if args.chance else chance_level(t, ch))
print("Chance AUPRC: " + ", ".join(f"{lab} {ch:.3f}" for lab, _, ch in TASKS.values()))

# ---- style: validated categorical slots 1-2; induced = hatched; text in neutral inks ----
COLOR = {"AMICI": "#257de0", "Baseline": "#f47230"}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "hatch.color": SURFACE, "hatch.linewidth": 1.2,
})


def bar_style(method, cond):
    return dict(facecolor=COLOR[method], hatch="///" if cond == "induced" else None,
                edgecolor=SURFACE, linewidth=1.5)


# ---- load ----
rows = []
for (m, c), folder in RUNS.items():
    f = RES / folder / "summary.csv"
    if not f.exists():
        raise SystemExit(f"missing {f}")
    s = pd.read_csv(f).iloc[0]
    rows.append(dict(method=m, condition=c, folder=folder, test_recon_loss=float(s["test_recon_loss"]),
                     **{t: float(s[t]) for t in TASKS}))
df = pd.DataFrame(rows).set_index(["method", "condition"])

table = df.copy()
for t, (lab, _, ch) in TASKS.items():
    for m in ("AMICI", "Baseline"):
        clean = df.loc[(m, "clean"), t]
        for c in ("clean", "induced"):
            table.loc[(m, c), f"{lab} signal kept vs own clean"] = (df.loc[(m, c), t] - ch) / (clean - ch)
            table.loc[(m, c), f"{lab} signal kept vs clean AMICI"] = (
                (df.loc[(m, c), t] - ch) / (df.loc[("AMICI", "clean"), t] - ch))
table.to_csv(OUT / "comparison_table.csv")
print(table.round(3).T.to_string())

ORDER = [("AMICI", "clean"), ("AMICI", "induced"), ("Baseline", "clean"), ("Baseline", "induced")]


def legend_handles():
    from matplotlib.patches import Patch
    return [Patch(label=f"{m}, {c}", **bar_style(m, c)) for m, c in ORDER]


# ---- fig 1: AUPRC per task ----
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
x = np.array([0, 0.9, 2.1, 3.0])  # small gap between the two methods
for ax, (t, (lab, _, ch)) in zip(axes, TASKS.items()):
    vals = [df.loc[k, t] for k in ORDER]
    for xi, k, v in zip(x, ORDER, vals):
        ax.bar(xi, v, width=0.82, **bar_style(*k))
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhline(ch, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(0.99, 0.99, f"- - chance {ch:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    ax.set_title(lab, loc="left")
    ax.set_xticks([0.45, 2.55], ["AMICI", "Baseline"])
    ax.tick_params(axis="x", length=0, labelsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.6, 3.6)
axes[0].set_ylabel("AUPRC")
fig.legend(handles=legend_handles(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=9)
fig.text(0.5, -0.02, "Solid = clean data, hatched = induced batch effect. Ground truth from the clean data in every run.",
         ha="center", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.92))
fig.savefig(OUT / "fig1_auprc_by_task.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---- fig 2: signal retained under the batch effect ----
fig, ax = plt.subplots(figsize=(7, 3.8))
xs = np.arange(len(TASKS))
w = 0.36
for j, m in enumerate(("AMICI", "Baseline")):
    vals = [table.loc[(m, "induced"), f"{lab} signal kept vs own clean"] * 100 for lab, _, _ in TASKS.values()]
    pos = xs + (j - 0.5) * (w + 0.03)
    ax.bar(pos, vals, width=w, color=COLOR[m], edgecolor=SURFACE, linewidth=1.5, label=m)
    for p, v in zip(pos, vals):
        ax.text(p, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
ax.axhline(100, color=INK2, lw=1, ls=(0, (3, 3)))
ax.text(xs[-1] + 0.55, 100, "no loss", ha="right", va="bottom", fontsize=7.5, color=INK2)
ax.set_xticks(xs, [lab for lab, _, _ in TASKS.values()])
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Above-chance AUPRC kept (%)")
ax.set_title("Signal kept under the induced batch effect", loc="left")
ax.set_ylim(0, max(140, ax.get_ylim()[1] + 10))
ax.legend(loc="upper left", fontsize=9, ncol=2)
fig.text(0.01, -0.03, "(induced − chance) / (same method on clean data − chance)", fontsize=8, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "fig2_signal_retained.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---- fig 3: fit vs accuracy (two panels, never a dual axis) ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.6))
for m in ("AMICI", "Baseline"):
    for ax, col in ((a1, "test_recon_loss"), (a2, "AUPRC_gene_task")):
        v = [df.loc[(m, "clean"), col], df.loc[(m, "induced"), col]]
        ax.plot([0, 1], v, color=COLOR[m], lw=2, marker="o", ms=8, mec=SURFACE, mew=2, label=m)
for ax, title, ylab in ((a1, "Model fit barely changes", "Test reconstruction loss (lower = better)"),
                        (a2, "Gene-task accuracy", "AUPRC")):
    ax.set_xticks([0, 1], ["clean", "induced"])
    ax.set_xlim(-0.2, 1.45)
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylab)
a2.set_ylim(0, 1.05)
lo, hi = df["test_recon_loss"].min(), df["test_recon_loss"].max()
a1.set_ylim(lo - 0.15, hi + 0.15)
for ax, col in ((a1, "test_recon_loss"), (a2, "AUPRC_gene_task")):
    ends = sorted(((df.loc[(m, "induced"), col], m) for m in ("AMICI", "Baseline")))
    gap = 0.07 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    (y0, m0), (y1, m1) = ends
    if y1 - y0 < gap:
        mid = (y0 + y1) / 2
        y0, y1 = mid - gap / 2, mid + gap / 2
    for y, m in ((y0, m0), (y1, m1)):
        ax.text(1.06, y, m, va="center", fontsize=8.5, color=INK)
fig.tight_layout()
fig.savefig(OUT / "fig3_fit_vs_accuracy.png", dpi=200, bbox_inches="tight")
plt.close(fig)


# ---- fig 4: PR curves (best effort: column names vary between repo versions) ----
def read_pr(path, max_points=3000):
    if not path.exists():
        return None
    d = pd.read_csv(path)
    cols = {c.lower(): c for c in d.columns}
    p = next((cols[c] for c in cols if "precision" in c), None)
    r = next((cols[c] for c in cols if "recall" in c), None)
    if p is None or r is None:
        print(f"  {path.name}: no precision/recall columns, found {list(d.columns)[:8]}")
        return None
    # several curves in one file (e.g. one per interaction): keep the AMICI rows if a method column exists
    meth = next((cols[c] for c in cols if c in ("method", "model")), None)
    if meth is not None:
        keep = d[meth].astype(str).str.contains("amici", case=False)
        d = d[keep] if keep.any() else d
    d = d[[r, p]].dropna().sort_values(r)
    if len(d) > max_points:
        d = d.iloc[np.linspace(0, len(d) - 1, max_points).astype(int)]
    return d[r].to_numpy(), d[p].to_numpy()


fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
any_curve = False
for ax, (t, (lab, prfile, ch)) in zip(axes, TASKS.items()):
    for m, c in ORDER:
        pr = read_pr(RES / RUNS[(m, c)] / prfile)
        if pr is None:
            continue
        any_curve = True
        ax.plot(pr[0], pr[1], color=COLOR[m], lw=2, ls="-" if c == "clean" else (0, (4, 2)),
                label=f"{m}, {c}")
    ax.axhline(ch, color=INK2, lw=1, ls=(0, (1, 2)))
    ax.set_title(lab, loc="left")
    ax.set_xlabel("Recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    if not ax.get_legend_handles_labels()[0]:
        ax.text(0.5, 0.5, "PR file not readable", ha="center", color=INK2, transform=ax.transAxes)
axes[0].set_ylabel("Precision")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=COLOR[m], lw=2, ls="-" if c == "clean" else (0, (4, 2)), label=f"{m}, {c}")
                    for m, c in ORDER], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), fontsize=9)
fig.text(0.5, -0.03, "Solid = clean, dashed = induced; dotted line = chance. AUPRCs are in fig1.",
         ha="center", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
if any_curve:
    fig.savefig(OUT / "fig4_pr_curves.png", dpi=200, bbox_inches="tight")
else:
    print("PR curves skipped: no readable *_pr.csv files")
plt.close(fig)

print(f"\nFigures written to {OUT}")