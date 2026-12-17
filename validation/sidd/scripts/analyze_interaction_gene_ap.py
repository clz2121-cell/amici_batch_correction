from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(
    "results/sigma_cuda_sweep/lab_style_full_dataset_rescoring"
)

df = pd.read_csv(ROOT / "all_18_models.csv")

CONDITIONS = ["clean", "sigma_0", "sigma_0p5",
              "sigma_1", "sigma_1p5", "sigma_2"]
SIGMAS = [0, 0.5, 1, 1.5, 2]
SEEDS = [21, 42, 99]

INTERACTIONS = {
    "gene_interaction_1": "Macrophages → DCIS",
    "gene_interaction_2": "T cells → Endothelial",
}

# Verify complete results
required = ["condition", "seed", *INTERACTIONS]
assert set(required).issubset(df.columns), (
    f"Missing columns: {set(required) - set(df.columns)}"
)

expected = {(c, s) for c in CONDITIONS for s in SEEDS}
actual = set(zip(df["condition"], df["seed"]))
assert actual == expected and len(df) == 18, (
    "Expected exactly 18 models (6 conditions × 3 seeds)"
)

df["condition"] = pd.Categorical(
    df["condition"], categories=CONDITIONS, ordered=True
)
df = df.sort_values(["condition", "seed"])

# 1. Mean and SD for each interaction
summary = (
    df.groupby("condition", observed=True)
    [list(INTERACTIONS)]
    .agg(["mean", "std"])
    .round(5)
)

summary.to_csv(ROOT / "interaction_gene_AP_summary.csv")

# 2. Paired changes relative to clean (same seed)
rows = []

for column, interaction in INTERACTIONS.items():
    clean = (
        df[df["condition"] == "clean"]
        .set_index("seed")[column]
    )

    for condition in CONDITIONS[1:]:
        subset = df[
            df["condition"] == condition
        ].set_index("seed")[column]

        for seed in SEEDS:
            baseline = float(clean.loc[seed])
            distorted = float(subset.loc[seed])

            rows.append({
                "interaction": interaction,
                "condition": condition,
                "seed": seed,
                "clean_AP": baseline,
                "distorted_AP": distorted,
                "AP_change": distorted - baseline,
                "relative_change_pct":
                    100 * (distorted - baseline) / baseline,
            })

changes = pd.DataFrame(rows)
changes.to_csv(
    ROOT / "interaction_gene_AP_paired_changes.csv",
    index=False
)

# 3. Plot individual seeds and mean ± SD
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, (column, title) in zip(
    axes, INTERACTIONS.items()
):
    clean_values = df[df["condition"] == "clean"][column]
    clean_mean = clean_values.mean()

    ax.axhline(
        clean_mean,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label=f"Clean mean ({clean_mean:.3f})"
    )

    for seed in SEEDS:
        values = (
            df[
                (df["seed"] == seed)
                & (df["condition"] != "clean")
            ]
            .set_index("condition")
            .reindex(CONDITIONS[1:])[column]
            .astype(float)
            .to_numpy()
        )

        ax.plot(
            SIGMAS, values,
            marker="o",
            alpha=0.35,
            label=f"Seed {seed}"
        )

    means = []
    stds = []

    for condition in CONDITIONS[1:]:
        values = df[
            df["condition"] == condition
        ][column]

        means.append(values.mean())
        stds.append(values.std())

    ax.errorbar(
        SIGMAS,
        means,
        yerr=stds,
        marker="o",
        linewidth=2.5,
        capsize=4,
        color="black",
        label="Mean ± SD"
    )

    ax.set_title(title)
    ax.set_xlabel("Log-normal σ (0 = Poisson control)")
    ax.set_xticks(SIGMAS)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

axes[0].set_ylabel("Gene identification AP")
fig.suptitle(
    "AMICI: Interaction-specific gene recovery across 3 seeds"
)
fig.tight_layout()

plot_path = ROOT / "interaction_gene_AP_by_seed.png"
fig.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close(fig)

# 4. Print results
print("\n=== INTERACTION GENE AP: MEAN ± SD ===")
print(summary.to_string())

print("\n=== MEAN PAIRED AP CHANGE VS CLEAN ===")
print(
    changes.groupby(
        ["interaction", "condition"],
        sort=False
    )[["AP_change", "relative_change_pct"]]
    .mean()
    .round(4)
    .to_string()
)

print("\n=== SEED-LEVEL CHANGES ===")
print(changes.round(4).to_string(index=False))

print(f"\nFigure saved: {plot_path}")
