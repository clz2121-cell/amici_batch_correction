"""Show how the gene-task AUPRC is built: genes ranked by AMICI score, with the ground-truth label.

    python inspect_gene_task.py                       # plain AMICI and AMICIBatch on the induced data
    python inspect_gene_task.py --top 30

Also writes CSVs to <results>/figures_amicibatch/:
    gene_task_ranked_<run>.csv     every gene x interaction, ranked, with label, precision and recall so far
    gene_task_check.csv            one row per run: recomputed AUPRCs vs the pipeline's, counts
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(Path.home() / "amici_repo/benchmarks/results_twoslice"))
ap.add_argument("--runs", nargs="+", default=["3ct_twoslice_induced_matched_40", "3ct_twoslice_induced_matched_batch_40"])
ap.add_argument("--top", type=int, default=20)
a = ap.parse_args()
OUT = Path(a.results) / "figures_amicibatch"
OUT.mkdir(parents=True, exist_ok=True)
checks = []

for run in a.runs:
    d = Path(a.results) / run
    gt = pd.read_csv(d / "ground_truth_genes.csv")[["gene", "interaction", "class", "log_fold_change"]]
    sc = pd.read_csv(d / "amici_gene_task_scores.csv")
    m = sc.merge(gt, on=["gene", "interaction"], how="inner")
    y = m["class"].astype(int).to_numpy()
    s = m["amici_scores"].to_numpy()
    reported = pd.read_csv(d / "amici_gene_task_pr.csv")["avg_precision_score"].iloc[0]

    print(f"\n{'=' * 90}\n{run}")
    print(f"  {len(m)} gene x interaction rows ({len(sc)} scores, {len(gt)} truth rows), "
          f"{y.sum()} true positives ({y.mean():.3f} = chance AUPRC)")
    print(f"  scores exactly 0: {(s == 0).sum()}   negative: {(s < 0).sum()}   positive: {(s > 0).sum()}")
    ap_raw, ap_abs = average_precision_score(y, s), average_precision_score(y, np.abs(s))
    print(f"  AUPRC recomputed, ranking by score:      {ap_raw:.6f}")
    print(f"  AUPRC recomputed, ranking by |score|:    {ap_abs:.6f}")
    print(f"  AUPRC in amici_gene_task_pr.csv:         {reported:.6f}")
    use_abs = abs(ap_abs - reported) < abs(ap_raw - reported)
    print(f"  -> the pipeline ranks by {'|score|' if use_abs else 'score'}")

    m["rank_key"] = np.abs(s) if use_abs else s
    m = m.sort_values("rank_key", ascending=False).reset_index(drop=True)
    m["rank"] = m.index + 1
    m["true?"] = np.where(m["class"] == 1, "YES", "no")
    m["precision_so_far"] = (m["class"] == 1).cumsum() / m["rank"]
    m["recall_so_far"] = (m["class"] == 1).cumsum() / y.sum()
    for inter, g in m.groupby("interaction"):
        print(f"  {inter}: {int(g['class'].sum())} true genes; best true gene at rank "
              f"{int(g.loc[g['class'] == 1, 'rank'].min())}")
    print(f"\n  Top {a.top} by {'|score|' if use_abs else 'score'}:")
    cols = ["rank", "gene", "interaction", "sender", "receiver", "amici_scores", "true?", "log_fold_change",
            "precision_so_far", "recall_so_far"]
    print(m[cols].head(a.top).round(3).to_string(index=False))

    m[cols].to_csv(OUT / f"gene_task_ranked_{run}.csv", index=False)
    checks.append(dict(run=run, n_rows=len(m), n_true=int(y.sum()), chance_auprc=y.mean(),
                       n_zero=int((s == 0).sum()), n_negative=int((s < 0).sum()), n_positive=int((s > 0).sum()),
                       auprc_by_score=ap_raw, auprc_by_abs_score=ap_abs, auprc_pipeline=reported,
                       ranked_by="abs_score" if use_abs else "score"))

pd.DataFrame(checks).to_csv(OUT / "gene_task_check.csv", index=False)
print(f"\nCSVs written to {OUT}")
