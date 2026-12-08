"""EchoGuard V32: training-only scientific dataset investigation."""

import time
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.fft import fft
from scipy.signal import sosfiltfilt, stft
from scipy.stats import mannwhitneyu
from sklearn.metrics import f1_score

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, RANGE_RESOLUTION,
    MTI_FILTER,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "dataset_audit_v32"

EPS = 1e-12

ACTIVITIES = {
    1: "Walking",
    2: "Sitting down",
    3: "Standing up",
    4: "Picking",
    5: "Drinking",
    6: "Falling",
}


def weighted_quantile(values, weights, q):

    order = np.argsort(values)

    values = np.asarray(values)[order]
    weights = np.asarray(weights)[order]

    if weights.sum() <= EPS:
        return 0.0

    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]

    return float(
        np.interp(q, cumulative, values)
    )


def signal_analysis(path):

    raw = np.load(
        path, allow_pickle=False
    )

    assert raw.ndim == 1
    assert raw.dtype == np.complex64
    assert raw.size % NTS == 0
    assert np.isfinite(raw).all()

    iq = raw.reshape(-1, NTS)

    rt = fft(iq, axis=1)[:, :NTS//2]

    moving = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    range_power = np.abs(moving)**2

    range_energy = range_power.mean(axis=0)

    selected = np.argsort(
        range_energy[1:]
    )[-8:] + 1

    slow = moving[:, selected].T

    f, t, z = stft(
        slow,
        fs=PRF,
        window="hann",
        nperseg=256,
        noverlap=224,
        nfft=512,
        return_onesided=False,
        boundary=None,
        padded=False,
        axis=-1,
    )

    velocity = f*WAVELENGTH/2

    order = np.argsort(velocity)

    velocity = velocity[order]

    power = np.sum(
        np.abs(z)**2,
        axis=0,
    )[order]

    power = np.maximum(
        power-np.quantile(
            power, .15,
            axis=1, keepdims=True,
        ),
        0,
    )

    energy = power.sum(axis=0)

    cumulative = np.cumsum(energy)

    cumulative /= cumulative[-1]+EPS

    lo = min(
        np.searchsorted(cumulative, .03),
        len(t)-1,
    )

    hi = min(
        max(
            np.searchsorted(cumulative, .97)+1,
            lo+1,
        ),
        len(t),
    )

    active = power[:, lo:hi]

    distribution = active.sum(axis=1)

    total = distribution.sum()+EPS

    speed = np.abs(velocity)

    weights = active / (
        active.sum(axis=0, keepdims=True)+EPS
    )

    frame_velocity = (
        weights*velocity[:, None]
    ).sum(axis=0)

    frame_speed = (
        weights*speed[:, None]
    ).sum(axis=0)

    ranges = (
        np.arange(NTS//2)
        * RANGE_RESOLUTION
    )

    frame_range = (
        range_power*ranges[None, :]
    ).sum(axis=1)/(range_power.sum(axis=1)+EPS)

    normalized_range = (
        range_energy/(range_energy.sum()+EPS)
    )

    features = {
        "duration_s": len(iq)/PRF,
        "active_duration_s": (hi-lo)*32/PRF,
        "active_fraction": (hi-lo)/len(t),

        "raw_rms": np.sqrt(
            np.mean(np.abs(raw)**2)
        ),

        "moving_energy_ratio": (
            np.sum(np.abs(moving)**2)
            /(np.sum(np.abs(rt)**2)+EPS)
        ),

        "dc_energy_ratio": (
            np.sum(np.abs(rt.mean(axis=0))**2)
            /(np.mean(np.abs(rt)**2, axis=0).sum()+EPS)
        ),

        "mean_absolute_velocity": (
            np.sum(speed*distribution)/total
        ),

        "speed_q50": weighted_quantile(
            speed, distribution, .50
        ),

        "speed_q90": weighted_quantile(
            speed, distribution, .90
        ),

        "speed_q95": weighted_quantile(
            speed, distribution, .95
        ),

        "slow_energy_share": (
            distribution[speed < .25].sum()/total
        ),

        "medium_energy_share": (
            distribution[
                (speed >= .25) & (speed < .8)
            ].sum()/total
        ),

        "fast_energy_share": (
            distribution[speed >= .8].sum()/total
        ),

        "positive_energy_share": (
            distribution[velocity > 0].sum()/total
        ),

        "direction_balance": (
            np.sum(np.sign(velocity)*distribution)
            /total
        ),

        "velocity_variation": (
            np.abs(np.diff(frame_velocity)).mean()
            if len(frame_velocity) > 1 else 0.0
        ),

        "speed_variation": (
            np.abs(np.diff(frame_speed)).mean()
            if len(frame_speed) > 1 else 0.0
        ),

        "range_centroid": (
            normalized_range*ranges
        ).sum(),

        "range_variation": (
            np.quantile(frame_range, .90)
            -np.quantile(frame_range, .10)
        ),

        "range_entropy": -np.sum(
            normalized_range
            * np.log(normalized_range+EPS)
        ),

        "dominant_range_share": (
            normalized_range.max()
        ),

        "energy_peak_to_mean": (
            energy.max()/(energy.mean()+EPS)
        ),

        "energy_concentration": (
            np.sort(energy)[-max(1, len(energy)//10):].sum()
            /(energy.sum()+EPS)
        ),
    }

    assert np.isfinite(
        list(features.values())
    ).all()

    return features, (velocity, t, power)


def plot_examples(meta, selections, filename):

    n = len(selections)

    columns = min(3, n)
    rows = int(np.ceil(n/columns))

    fig, axes = plt.subplots(
        rows, columns,
        figsize=(5*columns, 3.8*rows),
        squeeze=False,
    )

    for ax, (sample_id, title) in zip(
        axes.ravel(), selections
    ):

        _, (v, t, p) = signal_analysis(
            DATA/"train/radar"/f"{sample_id}.npy"
        )

        db = 10*np.log10(
            p/(p.max()+EPS)+EPS
        )

        image = ax.pcolormesh(
            t, v, db,
            shading="auto",
            vmin=-45,
            vmax=0,
            cmap="viridis",
        )

        ax.set_ylim(-3.2, 3.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Radial velocity (m/s)")

        fig.colorbar(
            image, ax=ax,
            label="Relative power (dB)",
        )

    for ax in axes.ravel()[n:]:
        ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        DEST/filename,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA/"train/metadata.csv",
        dtype={"sample_id": str},
    )

    assert len(meta) == 1331
    assert meta.sample_id.is_unique
    assert meta.subject_id.nunique() == 80
    assert set(meta.label) == set(ACTIVITIES)

    meta["activity"] = meta.label.map(
        ACTIVITIES
    )

    print("=== ECHOGUARD V32 DATASET AUDIT ===")

    print("\n=== CLASS DISTRIBUTION ===")
    print(meta.groupby(
        ["label", "activity"]
    ).size().to_string())

    site_counts = pd.crosstab(
        meta.site, meta.activity
    )

    print("\n=== SITE BY ACTIVITY ===")
    print(site_counts.to_string())

    site_counts.to_csv(
        DEST/"site_activity_counts.csv"
    )

    subject_counts = pd.crosstab(
        meta.subject_id, meta.activity
    )

    subject_counts.to_csv(
        DEST/"subject_activity_counts.csv"
    )

    rows = []

    for i, sample_id in enumerate(
        meta.sample_id, 1
    ):

        features, _ = signal_analysis(
            DATA/"train/radar"/f"{sample_id}.npy"
        )

        rows.append(features)

        if i % 100 == 0 or i == len(meta):

            print(
                f"[{i}/{len(meta)}] analyzed",
                flush=True,
            )

    physical = pd.DataFrame(rows)

    frame = pd.concat(
        [
            meta.reset_index(drop=True),
            physical,
        ],
        axis=1,
    )

    feature_names = list(physical.columns)

    assert np.isfinite(
        physical.to_numpy()
    ).all()

    frame.to_csv(
        DEST/"recording_statistics.csv",
        index=False,
    )

    print("\n=== PHYSICAL FEATURE MEDIANS BY CLASS ===")

    medians = frame.groupby(
        "activity"
    )[feature_names].median().T

    print(medians.round(4).to_string())

    medians.to_csv(
        DEST/"class_feature_medians.csv"
    )

    distributions = frame.groupby(
        "activity"
    )[feature_names].quantile(
        [.10, .25, .50, .75, .90]
    )

    distributions.to_csv(
        DEST/"class_feature_quantiles.csv"
    )

    # Paired within-subject analysis of classes 4 and 5.
    # Each subject receives equal weight.

    pair = frame[
        frame.label.isin([4, 5])
    ]

    effects = []

    for feature in feature_names:

        picking = pair.loc[
            pair.label == 4, feature
        ].to_numpy()

        drinking = pair.loc[
            pair.label == 5, feature
        ].to_numpy()

        pivot = pair.pivot_table(
            index="subject_id",
            columns="label",
            values=feature,
            aggfunc="median",
        ).dropna(subset=[4, 5])

        differences = pivot[4]-pivot[5]

        iqr = (
            pair[feature].quantile(.75)
            -pair[feature].quantile(.25)
        )

        u = mannwhitneyu(
            picking,
            drinking,
            alternative="two-sided",
        ).statistic

        auc = u/(len(picking)*len(drinking))

        effects.append({
            "feature": feature,
            "picking_median": np.median(picking),
            "drinking_median": np.median(drinking),
            "univariate_auc": max(auc, 1-auc),
            "paired_subjects": len(pivot),
            "paired_median_difference": differences.median(),
            "normalized_paired_effect": (
                differences.median()/iqr
                if iqr > EPS else np.nan
            ),
            "picking_higher_fraction": (
                differences > 0
            ).mean(),
            "equal_fraction": (
                differences == 0
            ).mean(),
        })

    effects = pd.DataFrame(effects)

    effects["absolute_effect"] = (
        effects.normalized_paired_effect.abs()
    )

    effects = effects.sort_values(
        "absolute_effect",
        ascending=False,
    )

    effects.to_csv(
        DEST/"picking_drinking_effects.csv",
        index=False,
    )

    print("\n=== PICKING VS DRINKING PHYSICAL EFFECTS ===")
    print(effects.round(4).to_string(index=False))

    site_features = frame.groupby(
        ["site", "activity"]
    )[feature_names].median()

    site_features.to_csv(
        DEST/"site_feature_medians.csv"
    )

    # Analyze existing held-out predictions.
    # No new model training or test-data access.

    for protocol in ["fresh_a", "fresh_b"]:

        historical = pd.read_csv(
            OUTPUT/"benchmark_v20"
            /f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        )

        assert historical.sample_id.is_unique

        assert set(historical.sample_id) == set(
            meta.sample_id
        )

        historical = historical.set_index(
            "sample_id"
        ).loc[meta.sample_id]

        for col in ["label", "subject_id", "site"]:

            assert np.array_equal(
                historical[col].to_numpy(),
                meta[col].to_numpy(),
            )

        frame[f"prediction_{protocol}"] = (
            historical.v18.to_numpy()
        )

        frame[f"error_{protocol}"] = (
            frame[f"prediction_{protocol}"]
            != frame.label
        )

        fold_rows = []

        for fold, group in historical.groupby("fold"):

            fold_rows.append({
                "fold": fold,
                "recordings": len(group),
                "subjects": group.subject_id.nunique(),
                "macro_f1": f1_score(
                    group.label,
                    group.v18,
                    average="macro",
                    labels=np.arange(1, 7),
                    zero_division=0,
                ),
                "errors": int(
                    (group.label != group.v18).sum()
                ),
            })

        print(f"\n=== FOLD VARIABILITY: {protocol} ===")

        print(
            pd.DataFrame(fold_rows)
            .round(4)
            .to_string(index=False)
        )

    frame["persistent_error"] = (
        frame.error_fresh_a
        & frame.error_fresh_b
    )

    persistent = frame[
        frame.persistent_error
    ]

    persistent.to_csv(
        DEST/"persistent_errors.csv",
        index=False,
    )

    print("\n=== PERSISTENT ERRORS BY CLASS ===")

    print(
        frame.groupby("activity")
        .persistent_error.agg(["sum", "count", "mean"])
        .round(4)
        .to_string()
    )

    print("\n=== PERSISTENT ERRORS BY SITE ===")

    print(
        frame.groupby("site")
        .persistent_error.agg(["sum", "count", "mean"])
        .round(4)
        .to_string()
    )

    subjects = frame.groupby(
        ["subject_id", "site"]
    ).persistent_error.agg(
        ["sum", "count", "mean"]
    ).sort_values(
        "mean", ascending=False
    )

    subjects.to_csv(
        DEST/"subject_difficulty.csv"
    )

    print("\n=== 10 MOST DIFFICULT SUBJECTS ===")
    print(subjects.head(10).round(4).to_string())

    error_comparison = []

    for label in [4, 5]:

        subset = frame[frame.label == label]

        correct = subset[
            ~subset.error_fresh_a
            & ~subset.error_fresh_b
        ]

        wrong = subset[
            subset.persistent_error
        ]

        for feature in feature_names:

            if len(wrong) == 0:
                continue

            iqr = (
                subset[feature].quantile(.75)
                -subset[feature].quantile(.25)
            )

            delta = (
                wrong[feature].median()
                -correct[feature].median()
            )

            error_comparison.append({
                "activity": ACTIVITIES[label],
                "feature": feature,
                "consistently_correct": len(correct),
                "persistently_wrong": len(wrong),
                "correct_median": correct[feature].median(),
                "wrong_median": wrong[feature].median(),
                "normalized_difference": (
                    delta/iqr if iqr > EPS else np.nan
                ),
            })

    errors = pd.DataFrame(error_comparison)

    errors["absolute_difference"] = (
        errors.normalized_difference.abs()
    )

    errors = errors.sort_values(
        "absolute_difference",
        ascending=False,
    )

    errors.to_csv(
        DEST/"error_feature_comparison.csv",
        index=False,
    )

    print("\n=== FEATURES ASSOCIATED WITH PERSISTENT ERRORS ===")
    print(errors.head(20).round(4).to_string(index=False))

    # Representative recordings selected by
    # proximity to each class's median speed.

    examples = []

    for label, activity in ACTIVITIES.items():

        subset = frame[frame.label == label]

        distance = np.abs(
            subset.mean_absolute_velocity
            -subset.mean_absolute_velocity.median()
        )

        row = subset.loc[distance.idxmin()]

        examples.append(
            (row.sample_id, activity)
        )

    plot_examples(
        meta, examples,
        "six_activity_signatures.png",
    )

    difficult = []

    for label in [4, 5]:

        subset = frame[frame.label == label]

        correct = subset[
            ~subset.error_fresh_a
            & ~subset.error_fresh_b
        ]

        confused = subset[
            (subset.prediction_fresh_a == 9-label)
            & (subset.prediction_fresh_b == 9-label)
        ]

        for name, group in [
            ("Correct", correct),
            ("Persistent confusion", confused),
        ]:

            if len(group):

                distance = np.abs(
                    group.mean_absolute_velocity
                    -group.mean_absolute_velocity.median()
                )

                row = group.loc[distance.idxmin()]

                difficult.append((
                    row.sample_id,
                    f"{ACTIVITIES[label]} — {name}",
                ))

    if difficult:

        plot_examples(
            meta, difficult,
            "picking_drinking_error_signatures.png",
        )

    frame.to_csv(
        DEST/"recording_statistics_with_errors.csv",
        index=False,
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Training recordings:", len(frame))
    print("Subjects:", frame.subject_id.nunique())
    print("Sites:", frame.site.nunique())
    print("Physical statistics:", len(feature_names))
    print("Persistent errors:", len(persistent))
    print("External data: No")
    print("Test data accessed: No")
    print("Model fitting: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V32 dataset audit completed.")


if __name__ == "__main__":
    main()
