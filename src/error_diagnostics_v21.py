"""EchoGuard V21: paired subject-level finalist diagnostics."""

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, confusion_matrix
from src.features_v2 import ROOT

SOURCE = ROOT / "outputs/benchmark_v20"
DEST = ROOT / "outputs/error_diagnostics_v21"

LABELS = np.arange(1, 7)
PROTOCOLS = ["fresh_a", "fresh_b"]

MODELS = [
    "v8", "v10", "v13", "v14",
    "v16", "v17", "v18", "v20_consensus",
]

SEED = 42
BOOTSTRAPS = 10000


def macro(y, pred):
    return f1_score(
        y, pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )


def f1_from_cm(cm):

    tp = np.diagonal(
        cm, axis1=-2, axis2=-1
    )

    denominator = (
        cm.sum(axis=-2) + cm.sum(axis=-1)
    )

    return np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(tp, dtype=float),
        where=denominator > 0,
    ).mean(axis=-1)


def main():

    DEST.mkdir(parents=True, exist_ok=True)

    frames = {
        protocol: pd.read_csv(
            SOURCE / f"oof_{protocol}.csv"
        ).sort_values(
            "sample_id"
        ).reset_index(drop=True)
        for protocol in PROTOCOLS
    }

    first = frames["fresh_a"]
    second = frames["fresh_b"]

    for field in [
        "sample_id", "subject_id", "label", "site"
    ]:
        assert np.array_equal(
            first[field], second[field]
        )

    assert len(first) == 1331
    assert first.sample_id.is_unique

    subjects = np.unique(first.subject_id)

    assert len(subjects) == 80

    y = first.label.to_numpy()

    # --------------------------------------------------
    # Paired bootstrap across subjects.
    # Preserve dependence between both partitions.
    # --------------------------------------------------

    rng = np.random.default_rng(SEED)

    draws = rng.multinomial(
        len(subjects),
        np.full(
            len(subjects), 1 / len(subjects)
        ),
        size=BOOTSTRAPS,
    )

    scores = {}

    for model in MODELS:

        protocol_scores = []

        for protocol in PROTOCOLS:

            frame = frames[protocol]

            matrices = np.stack([
                confusion_matrix(
                    frame.loc[
                        frame.subject_id == subject,
                        "label"
                    ],
                    frame.loc[
                        frame.subject_id == subject,
                        model
                    ],
                    labels=LABELS,
                )
                for subject in subjects
            ])

            sampled_cm = np.einsum(
                "bs,sij->bij",
                draws,
                matrices,
            )

            protocol_scores.append(
                f1_from_cm(sampled_cm)
            )

        scores[model] = np.mean(
            protocol_scores, axis=0
        )

    comparisons = []

    for model in MODELS:

        if model == "v10":
            continue

        delta = (
            scores[model] - scores["v10"]
        ) * 100

        comparisons.append({
            "model": model,
            "observed_pooled_gain_pp": 100 * np.mean([
                macro(y, frames[p][model])
                - macro(y, frames[p]["v10"])
                for p in PROTOCOLS
            ]),
            "bootstrap_mean_gain_pp": delta.mean(),
            "ci_lower_pp": np.quantile(delta, 0.025),
            "ci_upper_pp": np.quantile(delta, 0.975),
            "positive_resamples": np.mean(delta > 0),
        })

    bootstrap = pd.DataFrame(comparisons)

    print("=== V21 PAIRED SUBJECT BOOTSTRAP ===")

    print(
        bootstrap.sort_values(
            "observed_pooled_gain_pp",
            ascending=False,
        ).to_string(index=False)
    )

    bootstrap.to_csv(
        DEST / "paired_bootstrap.csv",
        index=False,
    )

    # --------------------------------------------------
    # Class-specific confusion diagnostics.
    # --------------------------------------------------

    class_rows = []
    site_rows = []
    oracle_rows = []

    print("\n=== V21 CLASS DIAGNOSTICS ===")

    for protocol, frame in frames.items():

        for model in ["v10", "v13", "v17", "v18"]:

            pred = frame[model].to_numpy()

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            f1 = f1_score(
                y, pred,
                labels=LABELS,
                average=None,
                zero_division=0,
            )

            for i, label in enumerate(LABELS):

                class_rows.append({
                    "protocol": protocol,
                    "model": model,
                    "class": label,
                    "f1": f1[i],
                    "errors": int(
                        cm[i].sum() - cm[i, i]
                    ),
                })

            for site, subset in frame.groupby("site"):

                site_rows.append({
                    "protocol": protocol,
                    "model": model,
                    "site": site,
                    "recordings": len(subset),
                    "errors": int(np.sum(
                        subset.label != subset[model]
                    )),
                    "macro_f1": f1_score(
                        subset.label,
                        subset[model],
                        labels=np.unique(subset.label),
                        average="macro",
                        zero_division=0,
                    ),
                })

        print(f"\n{protocol}: V18 confusion matrix")

        print(pd.DataFrame(
            confusion_matrix(
                y, frame.v18, labels=LABELS
            ),
            index=LABELS,
            columns=LABELS,
        ).to_string())

        # Diagnostic oracle:
        # Correct a mistake if ANY finalist
        # predicts its true label.

        predictions = frame[MODELS].to_numpy()

        any_correct = np.any(
            predictions == y[:, None],
            axis=1,
        )

        oracle = np.where(
            any_correct,
            y,
            frame.v18.to_numpy(),
        )

        # Hypothetically solve every 4/5 confusion.
        p18 = frame.v18.to_numpy()

        pair_error = (
            np.isin(y, [4, 5])
            & np.isin(p18, [4, 5])
            & (p18 != y)
        )

        perfect_pair = np.where(
            pair_error, y, p18
        )

        oracle_rows.append({
            "protocol": protocol,
            "v18_f1": macro(y, p18),
            "finalist_oracle_f1": macro(y, oracle),
            "recoverable_errors": int(np.sum(
                (p18 != y) & any_correct
            )),
            "all_finalists_wrong": int(np.sum(
                ~any_correct
            )),
            "perfect_pair_f1": macro(
                y, perfect_pair
            ),
        })

    classes = pd.DataFrame(class_rows)
    sites = pd.DataFrame(site_rows)
    oracles = pd.DataFrame(oracle_rows)

    classes.to_csv(
        DEST / "class_metrics.csv", index=False
    )

    sites.to_csv(
        DEST / "site_metrics.csv", index=False
    )

    oracles.to_csv(
        DEST / "oracle_diagnostics.csv", index=False
    )

    print("\n=== V21 PER-CLASS F1 ===")

    print(
        classes.pivot(
            index=["protocol", "class"],
            columns="model",
            values="f1",
        ).to_string()
    )

    # --------------------------------------------------
    # Persistent errors across both fresh partitions.
    # --------------------------------------------------

    wrong_a = first.v18.to_numpy() != y
    wrong_b = second.v18.to_numpy() != y

    persistent = wrong_a & wrong_b

    all_wrong_a = np.all(
        first[MODELS].to_numpy() != y[:, None],
        axis=1,
    )

    all_wrong_b = np.all(
        second[MODELS].to_numpy() != y[:, None],
        axis=1,
    )

    persistent_all = all_wrong_a & all_wrong_b

    errors = first[
        ["sample_id", "subject_id", "site", "label"]
    ].copy()

    errors["v18_fresh_a"] = first.v18
    errors["v18_fresh_b"] = second.v18
    errors["persistent_v18_error"] = persistent
    errors["persistent_all_finalists_error"] = (
        persistent_all
    )

    errors.to_csv(
        DEST / "persistent_errors.csv",
        index=False,
    )

    print("\n=== V21 PERSISTENT ERRORS ===")

    print("V18 wrong in both partitions:", persistent.sum())

    print(
        "Every finalist wrong in both:",
        persistent_all.sum(),
    )

    print(
        errors.loc[persistent]
        .groupby(["site", "label"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\n=== V21 ORACLE DIAGNOSTICS ===")
    print(oracles.to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Subjects: 80")
    print("Bootstrap resamples: 10000")
    print("Paired subject resampling: YES")
    print("Model parameters modified: No")
    print("Test data accessed: No")
    print("PASS: V21 diagnostics completed.")


if __name__ == "__main__":
    main()
