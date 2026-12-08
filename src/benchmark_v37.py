"""EchoGuard V37: frozen finalist generalization assessment."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.feature_audit_v33 import load_features
from src.selection_v34 import select_features
from src.benchmark_v4 import lightgbm
from src.benchmark_v36 import (
    fit_experts,
    combine,
    check,
)
from src.benchmark_v26 import macro

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v37"

LABELS = np.arange(1, 7)

REPRESENTATION = "no_duration512"


def fit_candidate(X, y, groups, sites, names, tr, va):

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    assert set(y[tr]) == set(LABELS)

    selectors = select_features(
        X[tr], y[tr], sites[tr], names
    )

    indices = selectors[REPRESENTATION]

    assert len(indices) == 512

    Xtr = X[tr][:, indices]
    Xva = X[va][:, indices]

    experts, _ = fit_experts(
        Xtr,
        y[tr],
        groups[tr],
        Xva,
    )

    lgbm = lightgbm()

    lgbm.fit(Xtr, y[tr])

    assert np.array_equal(
        lgbm.classes_, LABELS
    )

    experts["lightgbm"] = check(
        lgbm.predict_proba(Xva),
        len(va),
    )

    probability = check(
        combine(experts), len(va)
    )

    return probability, experts, indices


def metrics(y, pred):

    cm = confusion_matrix(
        y, pred, labels=LABELS
    )

    return {
        "pooled_f1": macro(y, pred),
        "errors": int(np.sum(y != pred)),
        "pair_errors": int(
            cm[3, 4] + cm[4, 3]
        ),
        "picking_recall": cm[3, 3]/cm[3].sum(),
        "drinking_recall": cm[4, 4]/cm[4].sum(),
        "fall_recall": cm[5, 5]/cm[5].sum(),
        "falls_detected": int(cm[5, 5]),
        "false_falls": int(
            np.sum((y != 6) & (pred == 6))
        ),
    }


def main():

    start = time.perf_counter()

    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        DATA/"train/metadata.csv",
        dtype={"sample_id": str},
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    X, names, families = load_features(meta)

    assert X.shape == (1331, 9659)

    print("=== V36 HISTORICAL RECONSTRUCTION ===")

    old = np.load(
        OUTPUT/"benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    cached = np.load(
        OUTPUT/"benchmark_v36/probabilities_original.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        old["sample_ids"].astype(str), ids
    )

    assert np.array_equal(
        cached["sample_ids"].astype(str), ids
    )

    assert np.array_equal(
        cached["classes"], LABELS
    )

    first_fold = np.min(old["folds"])

    tr = np.flatnonzero(
        old["folds"] != first_fold
    )

    va = np.flatnonzero(
        old["folds"] == first_fold
    )

    p, experts, _ = fit_candidate(
        X, y, groups, sites, names, tr, va
    )

    expected = cached[
        "no_duration512_ensemble"
    ][va]

    print(
        "Maximum probability difference:",
        np.max(np.abs(p-expected)),
    )

    assert np.allclose(
        p, expected,
        atol=1e-6,
        rtol=1e-5,
    )

    assert np.array_equal(
        p.argmax(axis=1),
        expected.argmax(axis=1),
    )

    print("PASS: V36 reconstruction")

    summaries = []
    fold_rows = []
    selected_rows = []

    for protocol in ["fresh_a", "fresh_b"]:

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        historical = pd.read_csv(
            OUTPUT/"benchmark_v20"
            /f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        )

        assert historical.sample_id.is_unique
        assert set(historical.sample_id) == set(ids)

        historical = historical.set_index(
            "sample_id"
        ).loc[ids]

        for col in ["label", "subject_id", "site"]:

            assert np.array_equal(
                historical[col], meta[col]
            )

        folds = historical.fold.to_numpy()

        assert len(np.unique(folds)) == 5

        reference = historical.v18.to_numpy()

        probabilities = np.full(
            (len(y), 6), np.nan
        )

        expert_probabilities = {
            name: np.full(
                (len(y), 6), np.nan
            )
            for name in [
                "catboost",
                "trees",
                "svm",
                "lightgbm",
            ]
        }

        coverage = np.zeros(
            len(y), dtype=int
        )

        for fold in sorted(np.unique(folds)):

            fold_start = time.perf_counter()

            tr = np.flatnonzero(folds != fold)
            va = np.flatnonzero(folds == fold)

            print(
                f"\nOuter fold: {fold}",
                flush=True,
            )

            p, experts, indices = fit_candidate(
                X, y, groups, sites,
                names, tr, va,
            )

            probabilities[va] = p

            for name, values in experts.items():

                expert_probabilities[name][va] = values

            pred = LABELS[p.argmax(axis=1)]

            for name, values in [
                ("v36_finalist", pred),
                ("v18_reference", reference[va]),
            ]:

                score = macro(
                    y[va], values, LABELS
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                print(
                    f"{name}: {score:.6f}",
                    flush=True,
                )

            for index in indices:

                selected_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "feature": names[index],
                    "family": families[index],
                })

            coverage[va] += 1

            print(
                "Fold seconds:",
                round(
                    time.perf_counter()-fold_start,
                    2,
                ),
                flush=True,
            )

        assert np.all(coverage == 1)

        check(probabilities, len(y))

        for p in expert_probabilities.values():

            check(p, len(y))

        predictions = {
            "v36_finalist": LABELS[
                probabilities.argmax(axis=1)
            ],
            "v18_reference": reference,
        }

        frame = meta.copy()
        frame["fold"] = folds

        for name, pred in predictions.items():

            frame[name] = pred

            scores = np.asarray([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ])

            summaries.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "fold_std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                **metrics(y, pred),
                "corrected_vs_v18": int(
                    np.sum(
                        (reference != y)
                        & (pred == y)
                    )
                ),
                "new_errors_vs_v18": int(
                    np.sum(
                        (reference == y)
                        & (pred != y)
                    )
                ),
            })

        frame.to_csv(
            DEST/f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST/f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=LABELS,
            v36_finalist=probabilities,
            **expert_probabilities,
        )

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        DEST/"model_comparison.csv",
        index=False,
    )

    pd.DataFrame(fold_rows).to_csv(
        DEST/"fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(selected_rows).to_csv(
        DEST/"selected_features.csv",
        index=False,
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["fresh_average"] = (
        ranking.fresh_a
        + ranking.fresh_b
    )/2

    ranking["gain_vs_v18_pp"] = 100*(
        ranking.fresh_average
        - ranking.loc[
            "v18_reference",
            "fresh_average",
        ]
    )

    ranking.to_csv(
        DEST/"model_ranking.csv"
    )

    print("\n=== V37 FINALIST RANKING ===")

    print(ranking.round(6).to_string())

    print("\n=== V37 FULL COMPARISON ===")

    print(summary.round(6).to_string(index=False))

    # Predeclared acceptance criteria.
    # Do not select a different candidate
    # using these results.

    candidate = ranking.loc["v36_finalist"]
    reference = ranking.loc["v18_reference"]

    gain = (
        candidate.fresh_average
        - reference.fresh_average
    )

    checks = {
        "Average fresh degradation <= 0.30 pp":
            gain >= -.003,

        "Fresh A degradation <= 0.50 pp":
            candidate.fresh_a
            - reference.fresh_a >= -.005,

        "Fresh B degradation <= 0.50 pp":
            candidate.fresh_b
            - reference.fresh_b >= -.005,
    }

    for protocol in ["fresh_a", "fresh_b"]:

        table = summary[
            summary.protocol == protocol
        ].set_index("model")

        a = table.loc["v36_finalist"]
        b = table.loc["v18_reference"]

        checks[
            f"{protocol}: at most one additional missed fall"
        ] = (
            a.falls_detected
            >= b.falls_detected-1
        )

        checks[
            f"{protocol}: at most one additional false fall"
        ] = (
            a.false_falls
            <= b.false_falls+1
        )

    print("\n=== PREDECLARED ACCEPTANCE GATE ===")

    for description, passed in checks.items():

        print(
            f"{description}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    approved = all(checks.values())

    print(
        "\nCandidate decision:",
        "ACCEPT" if approved else "HOLD",
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Historical V36 reconstruction: PASS")
    print("Outer folds: 10")
    print("Outer subject overlap: 0")
    print("Candidate architecture: frozen")
    print("Feature selection: outer training only")
    print("Direct six-class predictions: YES")
    print("Test data accessed: No")
    print("External data: No")
    print("Deep learning: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V37 generalization assessment completed.")


if __name__ == "__main__":
    main()
