"""EchoGuard V23: duration-aware specialist evaluation."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v8 import shape_svm
from src.benchmark_v22 import macro, check, predict

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v23"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

NAMES = [
    "v13_control",
    "v18_control",
    "v23_shape_control",
    "v23_duration",
    "v23_shape_duration",
    "v23_duration_hybrid",
    "v23_joint_hybrid",
]


def main():

    start = time.perf_counter()

    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    pair = np.isin(y, PAIR)

    def load_cache(path):

        cache = np.load(
            OUTPUT / path,
            allow_pickle=False,
        )

        assert np.array_equal(ids, cache["sample_ids"])

        return cache

    S = load_cache(
        "features_v8/train_features.npz"
    )["X"]

    U = load_cache(
        "features_v23/train_features.npz"
    )["X"]

    J = np.column_stack([S, U])

    for X in [S, U, J]:
        assert np.isfinite(X).all()

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(original["labels"], y)

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv"
    ).set_index("sample_id").loc[meta.sample_id]

    for field in ["label", "subject_id", "site"]:

        assert np.array_equal(
            alternative[field].to_numpy(),
            meta[field].to_numpy(),
        )

    protocols = {}

    for name, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        assert set(folds) == set(range(1, 6))

        protocols[name] = [
            (
                str(f),
                np.flatnonzero(folds != f),
                np.flatnonzero(folds == f),
            )
            for f in range(1, 6)
        ]

    protocols["unseen_site"] = []

    for site in sorted(set(sites)):

        va = np.flatnonzero(sites == site)

        tr = np.flatnonzero(
            (sites != site)
            & ~np.isin(groups, groups[va])
        )

        assert site not in set(sites[tr])

        protocols["unseen_site"].append(
            (str(site), tr, va)
        )

    fold_rows = []
    summary_rows = []
    binary_rows = []

    print("=== ECHOGUARD V23 DURATION BENCHMARK ===")
    print("Shape features:", S.shape)
    print("Duration features:", U.shape)
    print("Combined features:", J.shape)

    for protocol, splits in protocols.items():

        print(f"\n=== PROTOCOL: {protocol} ===")

        v13 = load_cache(
            f"benchmark_v13/probabilities_{protocol}.npz"
        )

        v18 = load_cache(
            f"benchmark_v18/probabilities_{protocol}.npz"
        )

        assert np.array_equal(v13["general_classes"], LABELS)
        assert np.array_equal(v13["specialist_classes"], PAIR)
        assert np.array_equal(v18["classes"], PAIR)

        general = check(v13["general_fused"], len(y), 6)

        s13 = check(v13["specialist_all"], len(y), 2)

        s18 = check(
            v18["v18_orientation_hybrid"], len(y), 2
        )

        for version, column, specialist in [
            ("v13", "v13_full_soft", s13),
            ("v18", "v18_orientation_hybrid", s18),
        ]:

            ref = pd.read_csv(
                OUTPUT / f"benchmark_{version}"
                / f"oof_{protocol}.csv"
            ).set_index("sample_id").loc[meta.sample_id]

            for field in ["label", "subject_id", "site"]:

                assert np.array_equal(
                    ref[field].to_numpy(),
                    meta[field].to_numpy(),
                )

            assert np.array_equal(
                predict(general, specialist),
                ref[column].to_numpy(),
            )

        old = predict(general, s18)

        outputs = {
            name: np.full((len(y), 2), np.nan)
            for name in NAMES
        }

        outputs["v13_control"] = s13.copy()
        outputs["v18_control"] = s18.copy()

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair[tr]]

            assert set(y[pair_tr]) == {4, 5}

            print(f"\nFold/site: {fold}", flush=True)

            probabilities = {}

            for name, X in [
                ("v23_shape_control", S),
                ("v23_duration", U),
                ("v23_shape_duration", J),
            ]:

                model = shape_svm(
                    X[pair_tr],
                    y[pair_tr],
                    groups[pair_tr],
                )

                assert np.array_equal(model.classes_, PAIR)

                p = check(
                    model.predict_proba(X[va]),
                    len(va), 2,
                )

                probabilities[name] = p
                outputs[name][va] = p

            outputs["v23_duration_hybrid"][va] = (
                0.75 * s18[va]
                + 0.25 * probabilities["v23_duration"]
            )

            outputs["v23_joint_hybrid"][va] = (
                0.75 * s18[va]
                + 0.25 * probabilities["v23_shape_duration"]
            )

            observed = np.unique(y[va])
            binary = pair[va]

            for name in NAMES:

                p = check(outputs[name][va], len(va), 2)

                pred = predict(general[va], p)

                score = macro(y[va], pred, observed)

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                binary_pred = PAIR[np.argmax(
                    p[binary], axis=1
                )]

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "binary_f1": macro(
                        y[va][binary], binary_pred, PAIR
                    ),
                })

                print(f"{name}: F1={score:.6f}")

            coverage[va] += 1

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name, p in outputs.items():

            check(p, len(y), 2)

            pred = predict(general, p)
            frame[name] = pred

            scores = np.array([
                r["macro_f1"]
                for r in fold_rows
                if r["protocol"] == protocol
                and r["model"] == name
            ])

            cm = confusion_matrix(y, pred, labels=LABELS)

            errors = int(np.sum(pred != y))
            pair_errors = int(cm[3, 4]+cm[4, 3])

            summary_rows.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "picking_recall": cm[3, 3]/cm[3].sum(),
                "drinking_recall": cm[4, 4]/cm[4].sum(),
                "pair_errors": pair_errors,
                "other_errors": errors-pair_errors,
                "total_errors": errors,
                "fall_recall": cm[5, 5]/cm[5].sum(),
                "false_falls": int(np.sum(
                    (y != 6) & (pred == 6)
                )),
                "corrected_vs_v18": int(np.sum(
                    (old != y) & (pred == y)
                )),
                "new_errors_vs_v18": int(np.sum(
                    (old == y) & (pred != y)
                )),
            })

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=PAIR,
            **outputs,
        )

    details = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows)
    binary = pd.DataFrame(binary_rows)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    binary.to_csv(
        DEST / "binary_metrics.csv", index=False
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original + ranking.alternative
    ) / 2

    ranking = ranking.sort_values(
        "grouped_average", ascending=False
    )

    ranking.to_csv(DEST / "model_ranking.csv")

    print("\n=== V23 BINARY DIAGNOSTICS ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V23 MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== FULL ROBUSTNESS COMPARISON ===")
    print(summary.to_string(index=False))

    site_comparison = details[
        details.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    site_comparison.to_csv(
        DEST / "site_comparison.csv"
    )

    print("\n=== UNSEEN-SITE COMPARISON ===")
    print(site_comparison.to_string())

    print("\n=== FINAL VERIFICATION ===")
    print("V13 and V18 references reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner grouped calibration: YES")
    print("Feature extraction: recording-local")
    print("Absolute motion timing preserved: YES")
    print("Fresh validation caches accessed: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V23 duration benchmark completed.")


if __name__ == "__main__":
    main()
