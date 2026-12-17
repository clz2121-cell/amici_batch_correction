
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

ROOT = Path(
    "results/sigma_cuda_sweep/lab_style_full_dataset_rescoring"
)
OUT = ROOT / "clean_vs_sigma2_gene_rank_analysis"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (21, 42, 99)

INTERACTIONS = {
    "interaction_1": "Macrophages → DCIS",
    "interaction_2": "T cells → Endothelial",
}


def load_scores(condition, seed, interaction):
    path = ROOT / condition / f"seed_{seed}" / "gene_scores.csv"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run full-dataset rescoring first."
        )

    df = pd.read_csv(
        path, dtype={"gene": str, "interaction": str}
    )

    required = {"gene", "interaction", "class", "amici_scores"}

    if not required.issubset(df):
        raise ValueError(f"Missing columns: {required - set(df)}")

    df = df.loc[
        df["interaction"] == interaction,
        ["gene", "class", "amici_scores"],
    ].copy()

    if len(df) != 500 or df["gene"].duplicated().any():
        raise ValueError(
            f"Expected 500 unique genes: {interaction}, {path}"
        )

    if not np.isfinite(df["amici_scores"]).all():
        raise ValueError(f"Invalid gene scores: {path}")

    df["class"] = df["class"].astype(int)

    if not df["class"].isin([0, 1]).all():
        raise ValueError(f"Invalid ground-truth labels: {path}")

    # Rank 1 means highest model score.
    # Gene names provide deterministic ordering for tied scores.
    df = df.sort_values(
        ["amici_scores", "gene"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    df["rank"] = np.arange(1, len(df) + 1)

    return df


all_rows = []
seed_rows = []
topk_rows = []
events = []

for interaction, label in INTERACTIONS.items():

    for seed in SEEDS:

        clean = load_scores("clean", seed, interaction)
        distorted = load_scores("sigma_2", seed, interaction)

        # Match the exact same genes between clean and sigma=2.
        joined = clean.rename(columns={
            "class": "class_clean",
            "amici_scores": "score_clean",
            "rank": "rank_clean",
        }).merge(
            distorted.rename(columns={
                "class": "class_sigma2",
                "amici_scores": "score_sigma2",
                "rank": "rank_sigma2",
            }),
            on="gene",
            how="inner",
            validate="one_to_one",
        )

        if len(joined) != 500:
            raise ValueError("Missing genes in comparison")

        if not (
            joined["class_clean"] == joined["class_sigma2"]
        ).all():
            raise ValueError("Ground-truth labels differ")

        joined = joined.drop(
            columns="class_sigma2"
        ).rename(columns={"class_clean": "class"})

        joined["interaction"] = interaction
        joined["seed"] = seed

        # Positive = gene moved DOWN in ranking.
        # Negative = gene moved UP.
        joined["rank_change"] = (
            joined["rank_sigma2"] - joined["rank_clean"]
        )

        all_rows.append(joined)

        ap_clean = average_precision_score(
            clean["class"], clean["amici_scores"]
        )
        ap_sigma2 = average_precision_score(
            distorted["class"], distorted["amici_scores"]
        )

        seed_rows.append({
            "interaction": label,
            "seed": seed,
            "AP_clean": ap_clean,
            "AP_sigma2": ap_sigma2,
            "AP_change": ap_sigma2 - ap_clean,
        })

        # Compare top 50, top 100, and top N-positive genes.
        n_pos = int(joined["class"].sum())

        for k in (50, 100, n_pos):

            clean_top = joined["rank_clean"] <= k
            sigma_top = joined["rank_sigma2"] <= k

            tp = joined["class"] == 1
            fp = ~tp

            topk_rows.append({
                "interaction": label,
                "seed": seed,
                "top_k": k,
                "TP_clean": int((tp & clean_top).sum()),
                "TP_sigma2": int((tp & sigma_top).sum()),
                "TP_lost": int(
                    (tp & clean_top & ~sigma_top).sum()
                ),
                "TP_gained": int(
                    (tp & ~clean_top & sigma_top).sum()
                ),
                "FP_entered": int(
                    (fp & ~clean_top & sigma_top).sum()
                ),
                "FP_exited": int(
                    (fp & clean_top & ~sigma_top).sum()
                ),
            })

            for event_name, mask in {
                "TP_lost": tp & clean_top & ~sigma_top,
                "FP_entered": fp & ~clean_top & sigma_top,
            }.items():

                if mask.any():

                    ev = joined.loc[
                        mask,
                        [
                            "gene",
                            "rank_clean",
                            "rank_sigma2",
                            "rank_change",
                        ],
                    ].copy()

                    ev["interaction"] = label
                    ev["seed"] = seed
                    ev["top_k"] = k
                    ev["event"] = event_name

                    events.append(ev)

        # Warn if the top-50 cutoff has tied scores.
        for condition, frame in (
            ("clean", clean),
            ("sigma_2", distorted),
        ):
            if (
                frame.iloc[49]["amici_scores"]
                == frame.iloc[50]["amici_scores"]
            ):
                print(
                    f"WARNING: top-50 boundary tie: "
                    f"{label}, seed={seed}, {condition}"
                )


# --------------------------------------------------
# SAVE GENE-LEVEL RESULTS
# --------------------------------------------------

all_genes = pd.concat(all_rows, ignore_index=True)
seed_summary = pd.DataFrame(seed_rows)
topk = pd.DataFrame(topk_rows)

all_genes.to_csv(
    OUT / "gene_rank_changes_all_seeds.csv",
    index=False,
)

seed_summary.to_csv(
    OUT / "AP_by_interaction_and_seed.csv",
    index=False,
)

topk.to_csv(
    OUT / "topk_recovery_by_seed.csv",
    index=False,
)


# --------------------------------------------------
# IDENTIFY REPEATED CHANGES ACROSS SEEDS
# --------------------------------------------------

if events:

    event_df = pd.concat(events, ignore_index=True)

    event_df.to_csv(
        OUT / "TP_lost_and_FP_entered.csv",
        index=False,
    )

    event_consensus = event_df.groupby(
        ["interaction", "top_k", "event", "gene"],
        as_index=False,
    )["seed"].nunique().rename(
        columns={"seed": "number_of_seeds"}
    )

    event_consensus.sort_values(
        "number_of_seeds", ascending=False
    ).to_csv(
        OUT / "topk_gene_event_consensus.csv",
        index=False,
    )

else:

    pd.DataFrame(columns=[
        "gene", "rank_clean", "rank_sigma2", "rank_change",
        "interaction", "seed", "top_k", "event",
    ]).to_csv(
        OUT / "TP_lost_and_FP_entered.csv",
        index=False,
    )


consensus = all_genes.groupby(
    ["interaction", "gene", "class"],
    as_index=False,
).agg(
    mean_rank_clean=("rank_clean", "mean"),
    mean_rank_sigma2=("rank_sigma2", "mean"),
    mean_rank_change=("rank_change", "mean"),
    seeds_rank_worse=(
        "rank_change",
        lambda v: int((v > 0).sum()),
    ),
    seeds_rank_better=(
        "rank_change",
        lambda v: int((v < 0).sum()),
    ),
)

tp_lost = all_genes.assign(
    loss=(
        (all_genes["class"] == 1)
        & (all_genes["rank_clean"] <= 50)
        & (all_genes["rank_sigma2"] > 50)
    ).astype(int)
).groupby(
    ["interaction", "gene"]
)["loss"].sum().rename(
    "loss_count"
).reset_index()

consensus = consensus.merge(
    tp_lost,
    on=["interaction", "gene"],
    validate="one_to_one",
)

consensus.rename(
    columns={"loss_count": "seeds_TP_lost_top50"},
    inplace=True,
)

consensus.to_csv(
    OUT / "gene_rank_consensus.csv",
    index=False,
)


# --------------------------------------------------
# PRINT SUMMARY AND CREATE FIGURES
# --------------------------------------------------

print("\n=== AP CLEAN VS SIGMA=2 ===")
print(seed_summary.round(4).to_string(index=False))

print("\n=== TOP-K RECOVERY: MEAN ACROSS SEEDS ===")
print(
    topk.groupby(
        ["interaction", "top_k"],
        sort=False,
    )[
        ["TP_clean", "TP_sigma2", "TP_lost", "FP_entered"]
    ].mean().round(2).to_string()
)

for interaction, label in INTERACTIONS.items():

    # Show the true-positive genes with the largest rank losses.
    part = consensus[
        (consensus["interaction"] == interaction)
        & (consensus["class"] == 1)
    ].sort_values(
        "mean_rank_change",
        ascending=False,
    ).head(15)

    print(
        f"\n=== {label}: TOP TRUE-GENE RANK DROPS ==="
    )

    print(
        part[
            [
                "gene",
                "mean_rank_clean",
                "mean_rank_sigma2",
                "mean_rank_change",
                "seeds_rank_worse",
                "seeds_TP_lost_top50",
            ]
        ].round(1).to_string(index=False)
    )

    plot_part = part.sort_values("mean_rank_change")

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        plot_part["gene"],
        plot_part["mean_rank_change"],
    )

    ax.set_xlabel(
        "Mean rank drop: clean → σ=2 (higher = worse)"
    )
    ax.set_title(
        f"Interaction-associated gene rank losses\n{label}"
    )

    fig.tight_layout()
    fig.savefig(
        OUT / f"{interaction}_top15_true_gene_rank_drops.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)


print("\nAnalysis complete.")
print(f"Saved results to: {OUT}")
print(
    "Rank changes identify affected genes, "
    "but do not establish the biological cause."
)
