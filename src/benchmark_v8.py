"""EchoGuard V8: classical spectrogram shape specialists."""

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
from src.benchmark_v5 import specialist_lgbm
from src.benchmark_v7 import refine

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v8"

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


def shape_svm(X, y, groups):
    """Binary SVM with subject-independent calibration."""

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(cv.split(X, y, groups))

    for tr, va in splits:
        assert not (
            set(groups[tr]) & set(groups[va])
        )
        assert set(y[tr]) == {4, 5}
        assert set(y[va]) == {4, 5}

    estimator = make_pipeline(
        StandardScaler(),
        SVC(
            C=3,
            gamma="scale",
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


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()

    v3 = np.load(
        OUTPUT / "features_v3/train_features.npz",
        allow_pickle=False,
    )

    v8 = np.load(
        OUTPUT / "features_v8/train_features.npz",
        allow_pickle=False,
    )

    general_cache = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    specialist_cache = np.load(
        OUTPUT / "benchmark_v5/specialist_oof_outputs.npz",
        allow_pickle=False,
    )

    for cache in [
        v3, v8, general_cache, specialist_cache
    ]:
        assert np.array_equal(
            ids, cache["sample_ids"]
        )

    for cache in [general_cache, specialist_cache]:
        assert np.array_equal(y, cache["labels"])

    assert np.array_equal(
        general_cache["classes"], LABELS
    )

    assert np.array_equal(
        specialist_cache["classes"], PAIR
    )

    fold_ids = general_cache["folds"]

    assert np.array_equal(
        fold_ids, specialist_cache["folds"]
    )

    assert set(fold_ids) == set(range(1, 6))

    assert (
        pd.DataFrame({
            "subject": groups,
            "fold": fold_ids,
        }).groupby("subject").fold.nunique() == 1
    ).all()

    X3 = v3["X"]
    X8 = v8["X"]

    assert X3.shape == (1331, 280)
    assert X8.shape == (1331, 992)
    assert np.isfinite(X3).all()
    assert np.isfinite(X8).all()

    matrices = {
        "shape": X8,
        "fusion": np.column_stack([X3, X8]),
    }

    general = general_cache["equal_weight_ensemble"]
    old = specialist_cache["lgbm_compact"]

    assert np.isfinite(general).all()
    assert np.isfinite(old).all()
    assert np.allclose(general.sum(axis=1), 1)
    assert np.allclose(old.sum(axis=1), 1)

    true_pair = np.isin(y, PAIR)

    results = []
    predictions = {}
    probabilities = {}

    def evaluate(name, specialist):
        pred = refine(general, specialist, weight=0.5)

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

        cm = confusion_matrix(y, pred, labels=LABELS)

        per_class = f1_score(
            y, pred,
            labels=LABELS,
            average=None,
            zero_division=0,
        )

        row = {
            "experiment": name,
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
            "pair_errors": int(cm[3, 4] + cm[4, 3]),
            "total_errors": int(np.sum(pred != y)),
        }

        for i, score in enumerate(scores, 1):
            row[f"fold_{i}"] = float(score)

        results.append(row)
        predictions[name] = pred
        probabilities[name] = specialist

        print(
            f"{name}: "
            f"F1={row['mean_macro_f1']:.6f} | "
            f"pair errors={row['pair_errors']} | "
            f"total errors={row['total_errors']}",
            flush=True,
        )

    print("=== ECHOGUARD V8 BENCHMARK ===")

    evaluate("v5_control", old)

    assert abs(
        results[0]["mean_macro_f1"] - 0.937862
    ) < 1e-5

    experiments = [
        ("shape_svm", "shape", "svm"),
        ("shape_lgbm", "shape", "lgbm"),
        ("fusion_lgbm", "fusion", "lgbm"),
    ]

    for name, feature_set, kind in experiments:
        X = matrices[feature_set]

        oof = np.full((len(y), 2), np.nan)
        coverage = np.zeros(len(y), dtype=int)

        print(
            f"\n--- {name}: {X.shape[1]} features ---",
            flush=True,
        )

        for fold in range(1, 6):
            tr = np.flatnonzero(
                (fold_ids != fold) & true_pair
            )

            va = np.flatnonzero(fold_ids == fold)

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[tr]) == {4, 5}

            if kind == "svm":
                model = shape_svm(
                    X[tr], y[tr], groups[tr]
                )
            else:
                model = specialist_lgbm()
                model.fit(X[tr], y[tr])

            assert np.array_equal(model.classes_, PAIR)

            oof[va] = model.predict_proba(X[va])
            coverage[va] += 1

            mask = true_pair[va]

            pred = PAIR[
                np.argmax(oof[va][mask], axis=1)
            ]

            score = f1_score(
                y[va][mask], pred,
                labels=PAIR,
                average="macro",
                zero_division=0,
            )

            print(
                f"Fold {fold}: binary F1={score:.6f}",
                flush=True,
            )

        assert np.all(coverage == 1)
        assert np.isfinite(oof).all()
        assert np.allclose(oof.sum(axis=1), 1)

        evaluate(name, oof)

    # Predefined complementary specialist fusion.
    hybrid = (
        probabilities["shape_svm"]
        + probabilities["shape_lgbm"]
        + old
    ) / 3

    evaluate("shape_hybrid", hybrid)

    ranking = pd.DataFrame(results).sort_values(
        "mean_macro_f1", ascending=False
    )

    ranking.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    frame = meta.copy()
    frame["fold"] = fold_ids

    for name, pred in predictions.items():
        frame[name] = pred

    frame.to_csv(
        DEST / "oof_predictions.csv", index=False
    )

    np.savez_compressed(
        DEST / "specialist_oof_outputs.npz",
        sample_ids=ids,
        labels=y,
        folds=fold_ids,
        classes=PAIR,
        **probabilities,
    )

    print("\n=== FINAL MODEL RANKING ===")

    print(ranking[[
        "experiment",
        "mean_macro_f1",
        "std_macro_f1",
        "picking_f1",
        "drinking_f1",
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

    control = results[0]

    print("\n=== IMPROVEMENT SUMMARY ===")
    print(f"V5 control: {control['mean_macro_f1']:.6f}")
    print(f"V8 best: {best.mean_macro_f1:.6f}")

    print(
        f"Improvement: "
        f"{100*(best.mean_macro_f1-control['mean_macro_f1']):+.4f} pp"
    )

    print("V5 pair errors:", control["pair_errors"])
    print("V8 pair errors:", best.pair_errors)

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
    print("PASS: V8 benchmark completed.")


if __name__ == "__main__":
    main()
