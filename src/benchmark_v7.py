"""EchoGuard V7: grouped calibration and heterogeneous fusion."""

import json
import time

import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.features_v2 import ROOT, DATA

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v7"

SEED = 42
LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

ACTIVITIES = [
    "Walking",
    "Sitting down",
    "Standing up",
    "Picking up an object",
    "Drinking",
    "Falling forward",
]


def calibrated_svm(X, y, groups, c, gamma, seed):
    """Calibrate using grouped inner cross-validation."""

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=seed,
    )

    splits = list(cv.split(X, y, groups))

    coverage = np.zeros(len(y), dtype=int)

    for tr, va in splits:
        assert not (
            set(groups[tr]) & set(groups[va])
        )

        assert set(y[tr]) == set(LABELS)
        assert set(y[va]) == set(LABELS)

        coverage[va] += 1

    assert np.all(coverage == 1)

    estimator = make_pipeline(
        StandardScaler(),
        SVC(
            C=c,
            gamma=gamma,
            kernel="rbf",
        ),
    )

    model = CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=splits,
        ensemble=False,
    )

    return model.fit(X, y)


def refine(general, specialist, weight=0.5):
    """Apply the binary specialist to predicted classes 4/5."""

    pred = LABELS[np.argmax(general, axis=1)]
    gate = np.isin(pred, PAIR)

    pair_proba = general[:, 3:5].copy()

    pair_proba /= np.maximum(
        pair_proba.sum(axis=1, keepdims=True),
        1e-12,
    )

    blend = (
        (1 - weight) * pair_proba
        + weight * specialist
    )

    refined = pred.copy()

    refined[gate] = PAIR[
        np.argmax(blend[gate], axis=1)
    ]

    assert np.array_equal(
        refined[~gate], pred[~gate]
    )

    return refined


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()

    caches = [
        np.load(OUTPUT / path, allow_pickle=False)
        for path in [
            "validation_v1/baseline_train_features.npz",
            "features_v2/train_features.npz",
            "features_v3/train_features.npz",
        ]
    ]

    for cache in caches:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.isfinite(cache["X"]).all()

    assert np.array_equal(y, caches[0]["y"])

    X0, X2, X3 = [cache["X"] for cache in caches]

    X_full = np.column_stack([X0, X2, X3])

    assert X_full.shape == (1331, 766)
    assert X3.shape == (1331, 280)

    general_cache = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    specialist_cache = np.load(
        OUTPUT / "benchmark_v5/specialist_oof_outputs.npz",
        allow_pickle=False,
    )

    fold_ids = general_cache["folds"]

    for cache in [general_cache, specialist_cache]:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.array_equal(y, cache["labels"])
        assert np.array_equal(fold_ids, cache["folds"])

    assert np.array_equal(
        general_cache["classes"], LABELS
    )

    assert np.array_equal(
        specialist_cache["classes"], PAIR
    )

    assert set(fold_ids) == set(range(1, 6))

    assert (
        pd.DataFrame({
            "subject": groups,
            "fold": fold_ids,
        }).groupby("subject").fold.nunique() == 1
    ).all()

    print("=== ECHOGUARD V7 BENCHMARK ===")

    svm_probabilities = {}

    configurations = [
        ("svm_full", X_full, 10, 0.0005),
        ("svm_compact", X3, 10, "scale"),
    ]

    for name, X, c, gamma in configurations:
        print(f"\n--- {name} ---", flush=True)

        oof = np.full((len(y), 6), np.nan)
        coverage = np.zeros(len(y), dtype=int)

        for fold in range(1, 6):
            tr = np.flatnonzero(fold_ids != fold)
            va = np.flatnonzero(fold_ids == fold)

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            model = calibrated_svm(
                X[tr],
                y[tr],
                groups[tr],
                c,
                gamma,
                SEED + fold,
            )

            assert np.array_equal(
                model.classes_, LABELS
            )

            oof[va] = model.predict_proba(X[va])

            coverage[va] += 1

            pred = LABELS[
                np.argmax(oof[va], axis=1)
            ]

            score = f1_score(
                y[va], pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )

            print(
                f"Fold {fold}: {score:.6f}",
                flush=True,
            )

        assert np.all(coverage == 1)
        assert np.isfinite(oof).all()
        assert np.allclose(oof.sum(axis=1), 1)

        svm_probabilities[name] = oof

    # Reuse validated tree-model probabilities.
    # Every prediction remains strictly out-of-fold.

    v4 = general_cache["equal_weight_ensemble"]

    compact = (
        general_cache["catboost_compact"]
        + general_cache["lightgbm_compact"]
    ) / 2

    full_svm = svm_probabilities["svm_full"]
    compact_svm = svm_probabilities["svm_compact"]

    general_candidates = {
        "v4": v4,

        "svm_full": full_svm,

        "svm_compact": compact_svm,

        "v4_svm": (
            0.75 * v4
            + 0.25 * full_svm
        ),

        "v4_compact": (
            0.75 * v4
            + 0.25 * compact
        ),

        "heterogeneous": (
            0.50 * v4
            + 0.25 * compact
            + 0.25 * full_svm
        ),

        "heterogeneous_dual_svm": (
            0.50 * v4
            + 0.25 * compact
            + 0.125 * full_svm
            + 0.125 * compact_svm
        ),
    }

    specialists = {
        "compact_specialist":
            specialist_cache["lgbm_compact"],

        "ensemble_specialist":
            specialist_cache["specialist_ensemble"],
    }

    for p in general_candidates.values():
        assert np.isfinite(p).all()
        assert np.allclose(p.sum(axis=1), 1)

    for p in specialists.values():
        assert np.isfinite(p).all()
        assert np.allclose(p.sum(axis=1), 1)

    results = []
    predictions = {}

    def evaluate(name, pred, general_name, specialist_name):
        scores = [
            f1_score(
                y[fold_ids == fold],
                pred[fold_ids == fold],
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
            for fold in range(1, 6)
        ]

        per_class = f1_score(
            y, pred,
            labels=LABELS,
            average=None,
            zero_division=0,
        )

        cm = confusion_matrix(
            y, pred, labels=LABELS
        )

        row = {
            "experiment": name,
            "general": general_name,
            "specialist": specialist_name,
            "mean_macro_f1": float(np.mean(scores)),
            "std_macro_f1": float(np.std(scores, ddof=1)),
            "pooled_oof_macro_f1": float(
                f1_score(
                    y, pred,
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),
            "picking_f1": float(per_class[3]),
            "drinking_f1": float(per_class[4]),
            "falling_f1": float(per_class[5]),
            "fall_recall": float(
                cm[5, 5] / cm[5].sum()
            ),
            "pair_errors": int(
                cm[3, 4] + cm[4, 3]
            ),
            "total_errors": int(np.sum(pred != y)),
        }

        for i, score in enumerate(scores, 1):
            row[f"fold_{i}"] = float(score)

        results.append(row)
        predictions[name] = pred

        print(
            f"{name}: "
            f"F1={row['mean_macro_f1']:.6f} | "
            f"pair errors={row['pair_errors']} | "
            f"total errors={row['total_errors']}",
            flush=True,
        )

    print("\n=== GENERAL AND SPECIALIST FUSION ===")

    for name, p in general_candidates.items():
        evaluate(
            name,
            LABELS[np.argmax(p, axis=1)],
            name,
            "none",
        )

        # Compare fixed 50% specialist refinements.
        for specialist_name, specialist in specialists.items():
            pred = refine(
                p, specialist, weight=0.5
            )

            evaluate(
                f"{name}_{specialist_name}",
                pred,
                name,
                specialist_name,
            )

    ranking = pd.DataFrame(results).sort_values(
        "mean_macro_f1", ascending=False
    )

    control = ranking.loc[
        ranking.experiment == "v4_compact_specialist"
    ].iloc[0]

    assert abs(
        control.mean_macro_f1 - 0.937862
    ) < 1e-5, "V5 control failed to reproduce"

    ranking.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    oof_frame = meta.copy()
    oof_frame["fold"] = fold_ids

    for name, pred in predictions.items():
        oof_frame[name] = pred

    oof_frame.to_csv(
        DEST / "oof_predictions.csv", index=False
    )

    np.savez_compressed(
        DEST / "general_oof_probabilities.npz",
        sample_ids=ids,
        labels=y,
        folds=fold_ids,
        classes=LABELS,
        **general_candidates,
    )

    print("\n=== FINAL MODEL RANKING ===")

    print(ranking[[
        "experiment",
        "mean_macro_f1",
        "std_macro_f1",
        "picking_f1",
        "drinking_f1",
        "falling_f1",
        "pair_errors",
        "total_errors",
    ]].to_string(index=False))

    best = ranking.iloc[0]
    pred = predictions[best.experiment]

    print("\n=== BEST MODEL ===")
    print(best.experiment)

    print("\n=== PER-CLASS PERFORMANCE ===")

    print(classification_report(
        y, pred,
        labels=LABELS,
        target_names=ACTIVITIES,
        digits=4,
        zero_division=0,
    ))

    print("=== CONFUSION MATRIX ===")
    print(confusion_matrix(y, pred, labels=LABELS))

    print("\n=== IMPROVEMENT SUMMARY ===")

    print(f"V5 control: {control.mean_macro_f1:.6f}")
    print(f"V7 best: {best.mean_macro_f1:.6f}")

    print(
        f"Improvement: "
        f"{100*(best.mean_macro_f1-control.mean_macro_f1):+.4f} pp"
    )

    print("V5 pair errors:", control.pair_errors)
    print("V7 pair errors:", best.pair_errors)

    (DEST / "best_model.json").write_text(
        json.dumps(best.to_dict(), indent=2, default=str)
    )

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("Outer subject leakage: 0")
    print("Inner calibration subject leakage: 0")
    print("Test data accessed: No")
    print("PASS: V7 benchmark completed.")


if __name__ == "__main__":
    main()
