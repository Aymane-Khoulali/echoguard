"""EchoGuard V34: direct multiclass feature ablation."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.feature_audit_v33 import load_features
from src.selection_v34 import select_features
from src.benchmark_v4 import lightgbm
from src.benchmark_v26 import macro

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v34"

LABELS = np.arange(1, 7)

NAMES = [
    "core",
    "top512",
    "pruned512",
    "pruned256",
    "site_robust512",
    "no_duration512",
]


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA / "train/metadata.csv",
        dtype={"sample_id": str},
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    X, names, families = load_features(meta)

    assert X.shape == (1331, 9659)

    assert set(families[:766]) == {
        "baseline",
        "spectral",
        "temporal_spectral",
    }

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        original["sample_ids"].astype(str), ids
    )

    assert np.array_equal(
        original["labels"], y
    )

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv",
        dtype={"sample_id": str},
    )

    assert alternative.sample_id.is_unique
    assert set(alternative.sample_id) == set(ids)

    alternative = alternative.set_index(
        "sample_id"
    ).loc[ids]

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            alternative[col].to_numpy(),
            meta[col].to_numpy(),
        )

    protocols = {}

    for name, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        protocols[name] = [
            (
                str(fold),
                np.flatnonzero(folds != fold),
                np.flatnonzero(folds == fold),
            )
            for fold in sorted(np.unique(folds))
        ]

    protocols["unseen_site"] = []

    for site in sorted(np.unique(sites)):

        va = np.flatnonzero(sites == site)

        tr = np.flatnonzero(
            (sites != site)
            & ~np.isin(groups, groups[va])
        )

        protocols["unseen_site"].append(
            (site, tr, va)
        )

    fold_rows = []
    selection_rows = []
    summary = []

    print("=== ECHOGUARD V34 FEATURE ABLATION ===")

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        historical = pd.read_csv(
            OUTPUT / "benchmark_v18"
            / f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        )

        assert historical.sample_id.is_unique
        assert set(historical.sample_id) == set(ids)

        historical = historical.set_index(
            "sample_id"
        ).loc[ids]

        for col in ["label", "subject_id", "site"]:

            assert np.array_equal(
                historical[col].to_numpy(),
                meta[col].to_numpy(),
            )

        reference = historical[
            "v18_orientation_hybrid"
        ].to_numpy()

        predictions = {
            name: np.full(len(y), -1, dtype=int)
            for name in NAMES
        }

        predictions["v18_reference"] = reference

        probabilities = {
            name: np.full(
                (len(y), 6), np.nan
            )
            for name in NAMES
        }

        coverage = np.zeros(
            len(y), dtype=int
        )

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr])
                & set(groups[va])
            )

            assert set(y[tr]) == set(LABELS)

            print(
                f"\nOuter fold/site: {fold}",
                flush=True,
            )

            # No access to outer validation values
            # or labels during feature selection.

            selectors = select_features(
                X[tr],
                y[tr],
                sites[tr],
                names,
            )

            observed = np.unique(y[va])

            for name, indices in selectors.items():

                assert len(indices) > 0

                model = lightgbm()

                model.fit(
                    X[tr][:, indices],
                    y[tr],
                )

                assert np.array_equal(
                    model.classes_, LABELS
                )

                p = model.predict_proba(
                    X[va][:, indices]
                )

                assert p.shape == (len(va), 6)
                assert np.isfinite(p).all()
                assert np.allclose(p.sum(axis=1), 1)

                pred = LABELS[
                    p.argmax(axis=1)
                ]

                predictions[name][va] = pred
                probabilities[name][va] = p

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "features": len(indices),
                    "macro_f1": score,
                })

                for i in indices:

                    selection_rows.append({
                        "protocol": protocol,
                        "fold": fold,
                        "model": name,
                        "feature": names[i],
                        "family": families[i],
                    })

                print(
                    f"{name}: "
                    f"features={len(indices)}, "
                    f"F1={score:.6f}",
                    flush=True,
                )

            fold_rows.append({
                "protocol": protocol,
                "fold": fold,
                "model": "v18_reference",
                "features": np.nan,
                "macro_f1": macro(
                    y[va], reference[va], observed
                ),
            })

            coverage[va] += 1

            print(
                "Fold seconds:",
                round(
                    time.perf_counter()-fold_start, 2
                ),
                flush=True,
            )

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name, pred in predictions.items():

            assert np.isin(pred, LABELS).all()

            frame[name] = pred

            scores = np.asarray([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ])

            counts = [
                row["features"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ]

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            summary.append({
                "protocol": protocol,
                "model": name,
                "mean_features": np.mean(counts),
                "mean_macro_f1": scores.mean(),
                "fold_std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "errors": int(np.sum(y != pred)),
                "pair_errors": int(
                    cm[3, 4]+cm[4, 3]
                ),
                "picking_recall": cm[3, 3]/cm[3].sum(),
                "drinking_recall": cm[4, 4]/cm[4].sum(),
                "fall_recall": cm[5, 5]/cm[5].sum(),
                "false_falls": int(
                    np.sum((y != 6) & (pred == 6))
                ),
                "corrected_vs_v18": int(
                    np.sum(
                        (reference != y) & (pred == y)
                    )
                ),
                "new_errors_vs_v18": int(
                    np.sum(
                        (reference == y) & (pred != y)
                    )
                ),
            })

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        for p in probabilities.values():

            assert np.isfinite(p).all()

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=LABELS,
            **probabilities,
        )

        pd.DataFrame(summary).to_csv(
            DEST / "model_comparison.csv",
            index=False,
        )

        pd.DataFrame(fold_rows).to_csv(
            DEST / "fold_metrics.csv",
            index=False,
        )

        pd.DataFrame(selection_rows).to_csv(
            DEST / "selected_features.csv",
            index=False,
        )

    result = pd.DataFrame(summary)
    folds = pd.DataFrame(fold_rows)
    selections = pd.DataFrame(selection_rows)

    ranking = result.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original
        + ranking.alternative
    )/2

    ranking["gain_vs_core_pp"] = 100*(
        ranking.grouped_average
        - ranking.loc["core", "grouped_average"]
    )

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V34 MODEL RANKING ===")

    print(ranking.round(6).to_string())

    print("\n=== V34 FULL COMPARISON ===")

    print(
        result.round(6)
        .to_string(index=False)
    )

    print("\n=== SELECTED FEATURE FAMILIES ===")

    grouped = selections[
        selections.protocol.isin(
            ["original", "alternative"]
        )
    ]

    family_counts = pd.crosstab(
        grouped.family,
        grouped.model,
    )/10

    print(
        family_counts.round(1).to_string()
    )

    family_counts.to_csv(
        DEST / "selected_family_counts.csv"
    )

    frequency = (
        grouped.groupby(
            ["model", "feature", "family"]
        ).size()
        .rename("selected_folds")
        .reset_index()
    )

    frequency.to_csv(
        DEST / "feature_selection_frequency.csv",
        index=False,
    )

    print("\n=== MOST STABLE PRUNED FEATURES ===")

    print(
        frequency[
            frequency.model == "pruned512"
        ].sort_values(
            "selected_folds",
            ascending=False,
        ).head(25).to_string(index=False)
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Validation protocols: 3")
    print("Outer folds: 17")
    print("Outer subject overlap: 0")
    print("Feature selection: training folds only")
    print("Correlation pruning: training folds only")
    print("Direct six-class prediction: YES")
    print("Post-processing: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V34 feature ablation completed.")


if __name__ == "__main__":
    main()
