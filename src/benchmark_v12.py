"""EchoGuard V12: range-resolved specialist benchmark."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    confusion_matrix,
)

from src.features_v2 import ROOT, DATA
from src.benchmark_v8 import shape_svm
from src.benchmark_v7 import refine

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v12"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])


def macro(y, pred, labels=LABELS):

    return f1_score(
        y, pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


def checked_proba(p, n):

    assert p.shape == (n, 2)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def main():

    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique

    cache = np.load(
        OUTPUT / "features_v12/train_features.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        ids, cache["sample_ids"]
    )

    R = cache["X_range"]
    X = cache["X"]

    assert np.isfinite(R).all()
    assert np.isfinite(X).all()

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        ids, original["sample_ids"]
    )

    assert np.array_equal(
        y, original["labels"]
    )

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv"
    ).set_index("sample_id").loc[meta.sample_id]

    assert np.array_equal(
        alternative.label.to_numpy(), y
    )

    assert np.array_equal(
        alternative.subject_id.to_numpy(),
        groups,
    )

    protocols = {}

    for name, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        assert set(folds) == set(range(1, 6))

        protocols[name] = [
            (
                str(fold),
                np.flatnonzero(folds != fold),
                np.flatnonzero(folds == fold),
            )
            for fold in range(1, 6)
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

    candidates = [
        "v8_control",
        "v10_control",
        "v11_stacking",
        "v12_range",
        "v12_range_doppler",
        "v12_v10_hybrid",
        "v12_v11_hybrid",
    ]

    fold_rows = []
    summary_rows = []
    binary_rows = []

    print("=== ECHOGUARD V12 BENCHMARK ===")
    print("Range-only features:", R.shape[1])
    print("Range-Doppler features:", X.shape[1])

    for protocol, splits in protocols.items():

        previous = np.load(
            OUTPUT / "robustness_v10"
            / f"probabilities_{protocol}.npz",
            allow_pickle=False,
        )

        stack_cache = np.load(
            OUTPUT / "benchmark_v11"
            / f"probabilities_{protocol}.npz",
            allow_pickle=False,
        )

        assert np.array_equal(
            ids, previous["sample_ids"]
        )

        assert np.array_equal(
            ids, stack_cache["sample_ids"]
        )

        assert np.array_equal(
            previous["general_classes"], LABELS
        )

        assert np.array_equal(
            previous["specialist_classes"], PAIR
        )

        assert np.array_equal(
            stack_cache["classes"], PAIR
        )

        general = previous["general"]

        assert general.shape == (len(y), 6)
        assert np.isfinite(general).all()
        assert np.allclose(general.sum(axis=1), 1)

        v8 = checked_proba(
            previous["v8_specialist"], len(y)
        )

        v10 = checked_proba(
            previous["v10_specialist"], len(y)
        )

        v11 = checked_proba(
            stack_cache["v11_stacking"], len(y)
        )

        reference = pd.read_csv(
            OUTPUT / "benchmark_v11"
            / f"oof_{protocol}.csv"
        )

        assert reference.sample_id.is_unique
        assert set(reference.sample_id) == set(
            meta.sample_id
        )

        reference = (
            reference.set_index("sample_id")
            .loc[meta.sample_id]
        )

        for field in ["label", "subject_id", "site"]:

            assert np.array_equal(
                reference[field].to_numpy(),
                meta[field].to_numpy(),
            )

        controls = {
            "v8_control": v8,
            "v10_control": v10,
            "v11_stacking": v11,
        }

        for name, p in controls.items():

            assert np.array_equal(
                refine(general, p, weight=0.5),
                reference[name].to_numpy(),
            )

        outputs = {
            name: p.copy()
            for name, p in controls.items()
        }

        for name in candidates[3:]:

            outputs[name] = np.full(
                (len(y), 2), np.nan
            )

        gate = np.isin(
            LABELS[np.argmax(general, axis=1)],
            PAIR,
        )

        coverage = np.zeros(
            len(y), dtype=int
        )

        print(f"\n=== PROTOCOL: {protocol} ===")

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[np.isin(y[tr], PAIR)]

            assert set(y[pair_tr]) == {4, 5}

            print(
                f"\nFold/site: {fold}",
                flush=True,
            )

            # Range-only specialist.
            range_model = shape_svm(
                R[pair_tr],
                y[pair_tr],
                groups[pair_tr],
            )

            assert np.array_equal(
                range_model.classes_, PAIR
            )

            p_range = checked_proba(
                range_model.predict_proba(R[va]),
                len(va),
            )

            # Spatially resolved Doppler specialist.
            joint_model = shape_svm(
                X[pair_tr],
                y[pair_tr],
                groups[pair_tr],
            )

            assert np.array_equal(
                joint_model.classes_, PAIR
            )

            p_joint = checked_proba(
                joint_model.predict_proba(X[va]),
                len(va),
            )

            outputs["v12_range"][va] = p_range

            outputs["v12_range_doppler"][va] = (
                p_joint
            )

            # Fixed, predefined blend weights.
            outputs["v12_v10_hybrid"][va] = (
                2 * v10[va] + p_joint
            ) / 3

            outputs["v12_v11_hybrid"][va] = (
                2 * v11[va] + p_joint
            ) / 3

            coverage[va] += 1

            # Binary diagnostic, independent of gate.
            pair_val = np.isin(y[va], PAIR)

            for name, p in [
                ("range_only", p_range),
                ("range_doppler", p_joint),
            ]:

                binary_pred = PAIR[
                    np.argmax(p[pair_val], axis=1)
                ]

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "binary_f1": float(
                        macro(
                            y[va][pair_val],
                            binary_pred,
                            PAIR,
                        )
                    ),
                })

            observed = np.unique(y[va])

            for name in candidates:

                p = checked_proba(
                    outputs[name][va], len(va)
                )

                pred = refine(
                    general[va], p, weight=0.5
                )

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": float(score),
                })

                print(f"{name}: F1={score:.6f}")

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name in candidates:

            p = checked_proba(
                outputs[name], len(y)
            )

            pred = refine(
                general, p, weight=0.5
            )

            assert np.array_equal(
                pred[~gate],
                reference.v8_control.to_numpy()[~gate],
            )

            frame[name] = pred

            scores = np.asarray([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ])

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            per_class = f1_score(
                y, pred,
                labels=LABELS,
                average=None,
                zero_division=0,
            )

            baseline = (
                reference.v10_control.to_numpy()
            )

            summary_rows.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": float(scores.mean()),
                "std": float(scores.std(ddof=1)),
                "worst_fold": float(scores.min()),
                "pooled_f1": float(macro(y, pred)),
                "picking_f1": float(per_class[3]),
                "drinking_f1": float(per_class[4]),
                "pair_errors": int(
                    cm[3, 4] + cm[4, 3]
                ),
                "total_errors": int(
                    np.sum(pred != y)
                ),
                "fall_recall": float(
                    cm[5, 5] / cm[5].sum()
                ),
                "corrected_vs_v10": int(np.sum(
                    (baseline != y) & (pred == y)
                )),
                "new_errors_vs_v10": int(np.sum(
                    (baseline == y) & (pred != y)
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
        DEST / "binary_fold_metrics.csv", index=False
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original
        + ranking.alternative
    ) / 2

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V12 BINARY DIAGNOSTICS ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V12 MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== FULL ROBUSTNESS COMPARISON ===")
    print(summary.to_string(index=False))

    print("\n=== UNSEEN-SITE COMPARISON ===")

    site_comparison = details[
        details.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    print(site_comparison.to_string())

    site_comparison.to_csv(
        DEST / "site_comparison.csv"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("V8, V10 and V11 controls reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Test data accessed: No")
    print("Non-gated predictions changed: 0")

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V12 benchmark completed.")


if __name__ == "__main__":
    main()
