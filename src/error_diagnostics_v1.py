"""EchoGuard: site, subject and class-level error diagnostics."""

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

from src.features_v2 import ROOT, DATA

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "error_diagnostics_v1"

LABELS = np.arange(1, 7)

ACTIVITIES = {
    1: "Walking",
    2: "Sitting down",
    3: "Standing up",
    4: "Picking up an object",
    5: "Drinking",
    6: "Falling forward",
}


def main():
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    assert meta.sample_id.is_unique

    sources = {
        "original": (
            "benchmark_v8/oof_predictions.csv",
            "shape_svm",
        ),
        "alternative": (
            "robustness_v1/oof_predictions.csv",
            "v8",
        ),
        "unseen_site": (
            "site_robustness_v1/oof_predictions.csv",
            "v8",
        ),
    }

    frame = meta.copy()

    for name, (path, column) in sources.items():

        source = pd.read_csv(OUTPUT / path)

        assert source.sample_id.is_unique
        assert set(source.sample_id) == set(meta.sample_id)

        source = (
            source.set_index("sample_id")
            .loc[meta.sample_id]
            .reset_index()
        )

        for field in ["label", "subject_id", "site"]:
            assert np.array_equal(
                source[field].to_numpy(),
                meta[field].to_numpy(),
            )

        frame[name] = source[column].to_numpy()

        assert set(frame[name]).issubset(set(LABELS))

        if name == "unseen_site":
            frame["v4_unseen_site"] = source["v4"].to_numpy()

    print("=== ECHOGUARD ERROR DIAGNOSTICS ===")

    # 1. Diagnose confusion directions by site.

    errors = frame[
        frame.label != frame.unseen_site
    ].copy()

    confusion = (
        errors.groupby(
            ["site", "label", "unseen_site"]
        )
        .size()
        .reset_index(name="count")
    )

    confusion["true_activity"] = (
        confusion.label.map(ACTIVITIES)
    )

    confusion["predicted_activity"] = (
        confusion.unseen_site.map(ACTIVITIES)
    )

    confusion = confusion.sort_values(
        ["site", "count"],
        ascending=[True, False],
    )

    confusion.to_csv(
        DEST / "site_error_breakdown.csv",
        index=False,
    )

    print("\n=== SITE ERROR BREAKDOWN ===")

    print(confusion[[
        "site",
        "true_activity",
        "predicted_activity",
        "count",
    ]].to_string(index=False))

    # 2. Determine where the specialist helps or hurts.

    rows = []

    for site, subset in frame.groupby("site"):

        old_correct = (
            subset.v4_unseen_site == subset.label
        )

        new_correct = (
            subset.unseen_site == subset.label
        )

        rows.append({
            "site": site,
            "corrected": int(
                (~old_correct & new_correct).sum()
            ),
            "new_errors": int(
                (old_correct & ~new_correct).sum()
            ),
            "changed_predictions": int(
                (
                    subset.v4_unseen_site
                    != subset.unseen_site
                ).sum()
            ),
            "fall_support": int(
                (subset.label == 6).sum()
            ),
            "missed_falls": int(
                (
                    (subset.label == 6)
                    & (subset.unseen_site != 6)
                ).sum()
            ),
            "false_fall_predictions": int(
                (
                    (subset.label != 6)
                    & (subset.unseen_site == 6)
                ).sum()
            ),
        })

    site_summary = pd.DataFrame(rows)

    site_summary.to_csv(
        DEST / "site_specialist_effect.csv",
        index=False,
    )

    print("\n=== SPECIALIST EFFECT AND FALL ERRORS ===")
    print(site_summary.to_string(index=False))

    # 3. Per-subject evaluation across all partitions.

    rows = []

    for name in sources:

        for subject, subset in frame.groupby("subject_id"):

            observed = sorted(subset.label.unique())

            rows.append({
                "evaluation": name,
                "subject_id": subject,
                "site": subset.site.iloc[0],
                "samples": len(subset),
                "classes_present": len(observed),
                "macro_f1": f1_score(
                    subset.label,
                    subset[name],
                    labels=observed,
                    average="macro",
                    zero_division=0,
                ),
                "accuracy": float(
                    np.mean(subset.label == subset[name])
                ),
                "errors": int(
                    (subset.label != subset[name]).sum()
                ),
            })

    subjects = pd.DataFrame(rows)

    assert len(subjects) == 240

    subjects.to_csv(
        DEST / "subject_metrics.csv",
        index=False,
    )

    print("\n=== PER-SUBJECT SUMMARY ===")

    print(
        subjects.groupby("evaluation")
        .macro_f1
        .agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max",
        ])
        .to_string()
    )

    worst = (
        subjects[
            subjects.evaluation == "unseen_site"
        ]
        .sort_values("macro_f1")
        .head(10)
    )

    print("\n=== TEN MOST CHALLENGING SUBJECTS ===")

    print(worst[[
        "subject_id",
        "site",
        "samples",
        "macro_f1",
        "errors",
    ]].to_string(index=False))

    # 4. Exploratory class-conditional site shifts.

    cache = np.load(
        OUTPUT / "features_v3/train_features.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        meta.sample_id.to_numpy(dtype=str),
        cache["sample_ids"],
    )

    X = cache["X"]
    names = cache["feature_names"].astype(str)

    assert np.isfinite(X).all()

    selected = [
        "w128_active_duration",
        "w384_active_duration",
        "w128_centroid_mean",
        "w384_centroid_mean",
        "w128_speed_mean",
        "w384_speed_mean",
    ]

    assert set(selected).issubset(set(names))

    rows = []

    for site in ["site_C", "site_E", "site_F"]:

        for label in LABELS:

            inside = (
                (meta.site == site)
                & (meta.label == label)
            ).to_numpy()

            outside = (
                (meta.site != site)
                & (meta.label == label)
            ).to_numpy()

            if inside.sum() < 5 or outside.sum() < 5:
                continue

            for feature in selected:

                col = int(
                    np.flatnonzero(names == feature)[0]
                )

                a = X[inside, col]
                b = X[outside, col]

                q25, q75 = np.percentile(b, [25, 75])
                iqr = float(q75 - q25)

                shift = (
                    float(
                        (np.median(a) - np.median(b)) / iqr
                    )
                    if iqr > 1e-12 else np.nan
                )

                rows.append({
                    "site": site,
                    "activity": ACTIVITIES[label],
                    "feature": feature,
                    "site_samples": len(a),
                    "site_median": float(np.median(a)),
                    "other_sites_median": float(np.median(b)),
                    "normalized_median_shift": shift,
                })

    shifts = pd.DataFrame(rows)

    shifts["absolute_shift"] = (
        shifts.normalized_median_shift.abs()
    )

    shifts = shifts.sort_values(
        "absolute_shift", ascending=False
    )

    shifts.to_csv(
        DEST / "class_conditional_site_shifts.csv",
        index=False,
    )

    print("\n=== LARGEST EXPLORATORY FEATURE SHIFTS ===")

    print(shifts.head(15).to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Subjects evaluated: 80")
    print("Evaluation protocols: 3")
    print("Models retrained: 0")
    print("Test data accessed: No")
    print("PASS: Error diagnostics completed.")


if __name__ == "__main__":
    main()
