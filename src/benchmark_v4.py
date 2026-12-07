"""EchoGuard V4: gradient boosting and probability fusion."""

import json
import time

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.features_v2 import ROOT, DATA

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v4"

SEED = 42
LABELS = np.arange(1, 7)

ACTIVITIES = [
    "Walking",
    "Sitting down",
    "Standing up",
    "Picking up an object",
    "Drinking",
    "Falling forward",
]


def extra_trees():
    return ExtraTreesClassifier(
        n_estimators=600,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=SEED,
        n_jobs=4,
    )


def catboost(depth=5):
    return CatBoostClassifier(
        iterations=700,
        depth=depth,
        learning_rate=0.05,
        loss_function="MultiClass",
        l2_leaf_reg=5,
        random_seed=SEED,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )


def lightgbm():
    return LGBMClassifier(
        objective="multiclass",
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=15,
        max_depth=6,
        min_child_samples=20,
        colsample_bytree=0.8,
        subsample=0.85,
        subsample_freq=1,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=SEED,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()

    baseline = np.load(
        OUTPUT / "validation_v1/baseline_train_features.npz",
        allow_pickle=False,
    )

    v2 = np.load(
        OUTPUT / "features_v2/train_features.npz",
        allow_pickle=False,
    )

    v3 = np.load(
        OUTPUT / "features_v3/train_features.npz",
        allow_pickle=False,
    )

    for cache in [baseline, v2, v3]:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.isfinite(cache["X"]).all()

    assert np.array_equal(y, baseline["y"])

    matrices = {
        "fusion": np.column_stack([
            baseline["X"], v2["X"], v3["X"]
        ]),
        "compact": v3["X"],
    }

    assert matrices["fusion"].shape == (1331, 766)
    assert matrices["compact"].shape == (1331, 280)

    fold_frame = pd.read_csv(
        OUTPUT / "validation_v1/oof_predictions.csv"
    )

    assert fold_frame.sample_id.is_unique

    fold_frame = (
        fold_frame.set_index("sample_id")
        .loc[meta.sample_id]
        .reset_index()
    )

    assert np.array_equal(
        fold_frame.subject_id.to_numpy(), groups
    )

    assert np.array_equal(
        fold_frame.label.to_numpy(), y
    )

    fold_ids = fold_frame.fold.to_numpy()

    assert set(fold_ids) == set(range(1, 6))

    assert (
        fold_frame.groupby("subject_id").fold.nunique() == 1
    ).all()

    experiments = [
        ("extra_trees_control", "fusion", extra_trees),
        ("catboost_d5", "fusion", lambda: catboost(5)),
        ("catboost_d7", "fusion", lambda: catboost(7)),
        ("catboost_compact", "compact", lambda: catboost(5)),
        ("lightgbm_full", "fusion", lightgbm),
        ("lightgbm_compact", "compact", lightgbm),
    ]

    probabilities = {}
    results = []
    predictions = {}

    def evaluate(name, proba, feature_count):
        assert proba.shape == (len(y), 6)
        assert np.isfinite(proba).all()
        assert np.allclose(proba.sum(axis=1), 1.0)

        pred = LABELS[np.argmax(proba, axis=1)]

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

        pooled = f1_score(
            y, pred,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )

        per_class = f1_score(
            y, pred,
            labels=LABELS,
            average=None,
            zero_division=0,
        )

        cm = confusion_matrix(y, pred, labels=LABELS)

        result = {
            "experiment": name,
            "features": feature_count,
            "mean_macro_f1": float(np.mean(scores)),
            "std_macro_f1": float(np.std(scores, ddof=1)),
            "pooled_oof_macro_f1": float(pooled),
            "picking_f1": float(per_class[3]),
            "drinking_f1": float(per_class[4]),
            "falling_f1": float(per_class[5]),
            "picking_drinking_errors": int(
                cm[3, 4] + cm[4, 3]
            ),
        }

        for i, score in enumerate(scores, 1):
            result[f"fold_{i}"] = float(score)

        results.append(result)
        predictions[name] = pred

        print(f"Mean F1: {np.mean(scores):.6f}")
        print(f"Pooled F1: {pooled:.6f}")
        print(f"Picking F1: {per_class[3]:.6f}")
        print(f"Drinking F1: {per_class[4]:.6f}")
        print("Picking/drinking errors:",
              cm[3, 4] + cm[4, 3])

    print("=== ECHOGUARD V4 BENCHMARK ===")
    print("Training recordings:", len(y))
    print("Independent subjects:", len(set(groups)))

    for name, feature_set, factory in experiments:
        X = matrices[feature_set]

        proba = np.full((len(y), 6), np.nan)
        coverage = np.zeros(len(y), dtype=int)

        print(
            f"\n--- {name}: {X.shape[1]} features ---",
            flush=True,
        )

        for fold in range(1, 6):
            tr = np.flatnonzero(fold_ids != fold)
            va = np.flatnonzero(fold_ids == fold)

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[tr]) == set(LABELS)
            assert set(y[va]) == set(LABELS)

            model = factory()
            model.fit(X[tr], y[tr])

            assert np.array_equal(
                model.classes_, LABELS
            )

            fold_proba = model.predict_proba(X[va])

            proba[va] = fold_proba
            coverage[va] += 1

            pred = LABELS[
                np.argmax(fold_proba, axis=1)
            ]

            score = f1_score(
                y[va], pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )

            print(f"Fold {fold}: {score:.6f}", flush=True)

        assert np.all(coverage == 1)
        assert np.isfinite(proba).all()

        probabilities[name] = proba

        evaluate(name, proba, X.shape[1])

    # Fixed equal-weight ensemble.
    # All component probabilities are out-of-fold.

    print("\n--- equal_weight_ensemble ---")

    ensemble = (
        probabilities["extra_trees_control"]
        + probabilities["catboost_d5"]
        + probabilities["lightgbm_full"]
    ) / 3.0

    probabilities["equal_weight_ensemble"] = ensemble

    evaluate("equal_weight_ensemble", ensemble, 766)

    ranking = pd.DataFrame(results).sort_values(
        "mean_macro_f1",
        ascending=False,
    )

    control = ranking.loc[
        ranking.experiment == "extra_trees_control"
    ].iloc[0]

    assert abs(
        float(control["mean_macro_f1"]) - 0.925599
    ) < 1e-5, "V3 control failed to reproduce"

    ranking.to_csv(
        DEST / "model_comparison.csv",
        index=False,
    )

    oof = meta.copy()
    oof["fold"] = fold_ids

    for name, pred in predictions.items():
        oof[name] = pred

    oof.to_csv(
        DEST / "oof_predictions.csv",
        index=False,
    )

    np.savez_compressed(
        DEST / "oof_probabilities.npz",
        sample_ids=ids,
        labels=y,
        folds=fold_ids,
        classes=LABELS,
        **probabilities,
    )

    print("\n=== FINAL MODEL RANKING ===")

    print(ranking[[
        "experiment",
        "features",
        "mean_macro_f1",
        "std_macro_f1",
        "picking_f1",
        "drinking_f1",
        "picking_drinking_errors",
    ]].to_string(index=False))

    best = ranking.iloc[0]
    best_name = best["experiment"]
    best_pred = predictions[best_name]

    print("\n=== BEST MODEL ===")
    print(best_name)

    print("\n=== PER-CLASS PERFORMANCE ===")

    print(classification_report(
        y,
        best_pred,
        labels=LABELS,
        target_names=ACTIVITIES,
        digits=4,
        zero_division=0,
    ))

    print("=== CONFUSION MATRIX ===")

    cm = confusion_matrix(
        y, best_pred, labels=LABELS
    )

    print(cm)

    pd.DataFrame(
        cm,
        index=ACTIVITIES,
        columns=ACTIVITIES,
    ).to_csv(DEST / "confusion_matrix.csv")

    improvement = (
        float(best["mean_macro_f1"])
        - float(control["mean_macro_f1"])
    ) * 100

    print("\n=== IMPROVEMENT SUMMARY ===")
    print(f"V3 control: {control['mean_macro_f1']:.6f}")
    print(f"V4 best: {best['mean_macro_f1']:.6f}")
    print(f"Improvement: {improvement:+.2f} pp")

    (DEST / "best_model.json").write_text(
        json.dumps(best.to_dict(), indent=2, default=str)
    )

    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("Subject leakage: 0")
    print("Test data accessed: No")
    print("PASS: V4 benchmark completed.")


if __name__ == "__main__":
    main()
