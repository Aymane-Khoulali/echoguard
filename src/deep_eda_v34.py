"""EchoGuard: deep exploratory training-data analysis."""

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu
from src.features_v2 import ROOT, DATA
from src.feature_audit_v33 import load_features

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "deep_eda_v34"

DEST.mkdir(parents=True, exist_ok=True)

ACTIVITIES = {
    1: "Walking",
    2: "Sitting",
    3: "Standing",
    4: "Picking",
    5: "Drinking",
    6: "Falling",
}

COLORS = [
    "#2563eb", "#0891b2", "#16a34a",
    "#ea580c", "#9333ea", "#dc2626"
]


def save(fig, filename):

    fig.tight_layout()

    fig.savefig(
        DEST / filename,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    meta = pd.read_csv(
        DATA / "train/metadata.csv",
        dtype={"sample_id": str},
    )

    frame = pd.read_csv(
        OUTPUT / "dataset_audit_v32"
        / "recording_statistics_with_errors.csv",
        dtype={"sample_id": str},
    )

    assert frame.sample_id.is_unique

    frame = frame.set_index(
        "sample_id"
    ).loc[meta.sample_id].reset_index()

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            frame[col], meta[col]
        )

    X, names, families = load_features(meta)

    audit = pd.read_csv(
        OUTPUT / "feature_audit_v33"
        / "individual_feature_audit.csv"
    )

    assert np.array_equal(
        audit.feature.to_numpy(), names
    )

    y = meta.label.to_numpy()
    sites = meta.site.to_numpy()

    print("=== ECHOGUARD DEEP EDA ===")

    # 1. Dataset composition and class imbalance.

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5)
    )

    counts = meta.label.value_counts().sort_index()

    axes[0].bar(
        list(ACTIVITIES.values()),
        counts.values,
        color=COLORS,
    )

    axes[0].set_title("Training activity distribution")
    axes[0].set_ylabel("Recordings")
    axes[0].tick_params(axis="x", rotation=30)

    table = pd.crosstab(
        meta.site, meta.label
    ).reindex(columns=range(1, 7), fill_value=0)

    image = axes[1].imshow(
        table.values,
        cmap="Blues",
        aspect="auto",
    )

    axes[1].set_xticks(
        range(6),
        list(ACTIVITIES.values()),
        rotation=30,
    )

    axes[1].set_yticks(
        range(len(table)),
        table.index,
    )

    for i in range(len(table)):

        for j in range(6):

            axes[1].text(
                j, i, table.iloc[i, j],
                ha="center", va="center",
            )

    axes[1].set_title("Site and activity composition")

    fig.colorbar(image, ax=axes[1])

    save(fig, "01_dataset_composition.png")

    # 2. Physical distributions across classes.

    physical = [
        "duration_s",
        "active_fraction",
        "mean_absolute_velocity",
        "speed_q50",
        "speed_q90",
        "slow_energy_share",
        "direction_balance",
        "range_variation",
        "energy_concentration",
    ]

    fig, axes = plt.subplots(
        3, 3, figsize=(17, 13)
    )

    for ax, feature in zip(
        axes.ravel(), physical
    ):

        values = [
            frame.loc[
                frame.label == label,
                feature
            ].to_numpy()
            for label in ACTIVITIES
        ]

        boxes = ax.boxplot(
            values,
            tick_labels=list(ACTIVITIES.values()),
            showfliers=False,
            patch_artist=True,
        )

        for box, color in zip(
            boxes["boxes"], COLORS
        ):

            box.set_facecolor(color)
            box.set_alpha(.55)

        ax.set_title(feature)
        ax.tick_params(axis="x", rotation=35)

    save(fig, "02_physical_distributions.png")

    # 3. Persistent errors and class overlap.

    pair = frame[
        frame.label.isin([4, 5])
    ].copy()

    fig, ax = plt.subplots(figsize=(9, 7))

    for label, color in [
        (4, "#ea580c"),
        (5, "#9333ea"),
    ]:

        correct = pair[
            (pair.label == label)
            & ~pair.persistent_error
        ]

        wrong = pair[
            (pair.label == label)
            & pair.persistent_error
        ]

        ax.scatter(
            correct.speed_q50,
            correct.moving_energy_ratio,
            s=20, alpha=.45,
            color=color,
            label=f"{ACTIVITIES[label]}: other",
        )

        ax.scatter(
            wrong.speed_q50,
            wrong.moving_energy_ratio,
            s=65,
            marker="x",
            color=color,
            label=f"{ACTIVITIES[label]}: persistent error",
        )

    ax.set_yscale("log")
    ax.set_xlabel("Energy-weighted median speed (m/s)")
    ax.set_ylabel("Moving energy ratio")
    ax.set_title("Picking/drinking overlap and persistent errors")
    ax.legend()

    save(fig, "03_picking_drinking_overlap.png")

    # 4. Within-subject physical contrasts.

    selected = [
        "speed_q50",
        "mean_absolute_velocity",
        "slow_energy_share",
        "moving_energy_ratio",
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 10)
    )

    for ax, feature in zip(
        axes.ravel(), selected
    ):

        pivot = pair.pivot_table(
            index="subject_id",
            columns="label",
            values=feature,
            aggfunc="median",
        ).dropna()

        for _, row in pivot.iterrows():

            ax.plot(
                [0, 1],
                [row[4], row[5]],
                color="gray",
                alpha=.22,
            )

        ax.scatter(
            np.zeros(len(pivot)),
            pivot[4],
            color="#ea580c",
            s=15,
        )

        ax.scatter(
            np.ones(len(pivot)),
            pivot[5],
            color="#9333ea",
            s=15,
        )

        ax.set_xticks(
            [0, 1], ["Picking", "Drinking"]
        )

        ax.set_title(feature)

    save(fig, "04_within_subject_contrasts.png")

    # 5. Feature relevance versus redundancy.

    valid = audit[~audit.constant].copy()

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6)
    )

    for family, subset in valid.groupby("family"):

        axes[0].scatter(
            subset.multiclass_eta2,
            subset.site_conditional_eta2,
            s=9, alpha=.30,
            label=family,
        )

        axes[1].scatter(
            subset.pair_auc,
            subset.strongest_abs_spearman,
            s=9, alpha=.30,
        )

    axes[0].set_xlabel("Class discrimination: eta squared")
    axes[0].set_ylabel("Within-class site association")
    axes[0].set_title("Discrimination versus site sensitivity")

    axes[1].set_xlabel("Picking/drinking AUC")
    axes[1].set_ylabel("Maximum absolute Spearman correlation")
    axes[1].set_title("Discrimination versus redundancy")

    axes[0].legend(
        fontsize=7, ncol=2
    )

    save(fig, "05_feature_relevance_redundancy.png")

    # 6. Verify whether strong individual features
    # preserve discrimination within each site.

    top = valid.sort_values(
        "pair_auc", ascending=False
    ).head(30)

    rows = []

    for index, feature in top.iterrows():

        direction = (
            1 if feature.picking_auc >= .5 else -1
        )

        for site in sorted(np.unique(sites)):

            picking = direction * X[
                (sites == site) & (y == 4),
                index,
            ]

            drinking = direction * X[
                (sites == site) & (y == 5),
                index,
            ]

            if not len(picking) or not len(drinking):
                continue

            u = mannwhitneyu(
                picking, drinking
            ).statistic

            auc = u / (
                len(picking)*len(drinking)
            )

            rows.append({
                "feature": feature.feature,
                "site": site,
                "auc": auc,
                "picking_count": len(picking),
                "drinking_count": len(drinking),
            })

    site_auc = pd.DataFrame(rows)

    site_auc.to_csv(
        DEST / "within_site_feature_auc.csv",
        index=False,
    )

    pivot = site_auc.pivot(
        index="feature",
        columns="site",
        values="auc",
    )

    pivot = pivot.loc[top.feature]

    fig, ax = plt.subplots(figsize=(13, 14))

    image = ax.imshow(
        pivot.values,
        aspect="auto",
        cmap="RdYlGn",
        vmin=0, vmax=1,
    )

    ax.set_xticks(
        range(len(pivot.columns)),
        pivot.columns,
    )

    ax.set_yticks(
        range(len(pivot)),
        pivot.index,
        fontsize=7,
    )

    ax.set_title("Top features: discrimination within each site")

    fig.colorbar(image, ax=ax, label="Oriented AUC")

    save(fig, "06_within_site_discrimination.png")

    robustness = pivot.agg(
        ["mean", "min", "std"], axis=1
    ).sort_values("min", ascending=False)

    robustness.to_csv(
        DEST / "feature_site_robustness.csv"
    )

    print("\n=== STRONGEST FEATURES ACROSS SITES ===")

    print(
        robustness.head(15)
        .round(4).to_string()
    )

    # 7. Investigate recording duration as
    # a potential acquisition-protocol shortcut.

    duration = frame.groupby(
        ["site", "activity"]
    ).duration_s.agg(
        ["count", "min", "median", "max", "nunique"]
    )

    duration.to_csv(
        DEST / "duration_by_site_activity.csv"
    )

    print("\n=== RECORDING DURATION BY SITE AND ACTIVITY ===")

    print(duration.round(3).to_string())

    # 8. Subject-level difficulty.

    difficulty = frame.groupby(
        ["site", "subject_id"]
    ).persistent_error.mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    site_values = [
        difficulty.loc[site].to_numpy()*100
        for site in sorted(np.unique(sites))
    ]

    ax.boxplot(
        site_values,
        tick_labels=sorted(np.unique(sites)),
    )

    ax.set_ylabel("Persistent error rate (%)")
    ax.set_title("Subject difficulty by recording site")

    save(fig, "07_subject_difficulty.png")

    # 9. Correlation heatmap of the top pair features.

    indices = top.index.to_numpy()[:25]

    correlation = pd.DataFrame(
        X[:, indices]
    ).corr(method="spearman")

    fig, ax = plt.subplots(figsize=(11, 10))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1, vmax=1,
    )

    ax.set_title("Redundancy among top discriminative features")

    ax.set_xticks(range(len(indices)))
    ax.set_yticks(range(len(indices)))

    ax.set_xticklabels(
        range(1, len(indices)+1),
        fontsize=8,
    )

    ax.set_yticklabels(
        range(1, len(indices)+1),
        fontsize=8,
    )

    fig.colorbar(image, ax=ax)

    save(fig, "08_top_feature_correlation.png")

    pd.DataFrame({
        "position": np.arange(1, len(indices)+1),
        "feature": names[indices],
    }).to_csv(
        DEST / "correlation_feature_legend.csv",
        index=False,
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Training recordings:", len(meta))
    print("Feature dimensions:", X.shape[1])
    print("EDA figures:", len(list(DEST.glob("*.png"))))
    print("Test data accessed: No")
    print("Model fitting: No")
    print("PASS: deep EDA completed.")


if __name__ == "__main__":
    main()
