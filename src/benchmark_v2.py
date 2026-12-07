"""EchoGuard V2: controlled feature and model benchmark."""

from pathlib import Path
import time
import json

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

SEED = 42
LABELS = [1, 2, 3, 4, 5, 6]


def svm():
    return make_pipeline(
        StandardScaler(),
        SVC(C=10, kernel="rbf", gamma="scale"),
    )


def logistic():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=3000,
            random_state=SEED,
        ),
    )


def extra_trees():
    return ExtraTreesClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=SEED,
        n_jobs=4,
    )


def main():
    start = time.perf_counter()

    destination = OUTPUT / "benchmark_v2"
    destination.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    baseline = np.load(
        OUTPUT / "validation_v1/baseline_train_features.npz",
        allow_pickle=False,
    )

    advanced = np.load(
        OUTPUT / "features_v2/train_features.npz",
        allow_pickle=False,
    )

    folds = pd.read_csv(
        OUTPUT / "validation_v1/oof_predictions.csv"
    )

    ids = meta.sample_id.to_numpy(dtype=str)

    assert np.array_equal(ids, baseline["sample_ids"])
    assert np.array_equal(ids, advanced["sample_ids"])

    assert folds.sample_id.is_unique

    folds = (
        folds.set_index("sample_id")
        .loc[meta.sample_id]
        .reset_index()
    )

    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    fold_ids = folds.fold.to_numpy()

    assert np.array_equal(y, baseline["y"])
    assert set(fold_ids) == set(range(1, 6))

    assert (
        folds.groupby("subject_id").fold.nunique() == 1
    ).all()

    X0 = baseline["X"]
    X2 = advanced["X"]

    names = advanced["feature_names"]

    coherent_mask = np.char.startswith(names, "coherent")
    spectral_mask = ~np.char.startswith(names, "range")

    matrices = {
        "baseline": X0,
        "coherent": np.column_stack([
            X0, X2[:, coherent_mask]
        ]),
        "spectral": np.column_stack([
            X0, X2[:, spectral_mask]
        ]),
        "full": np.column_stack([X0, X2]),
    }

    experiments = [
        ("baseline_logistic", "baseline", logistic),
        ("baseline_svm", "baseline", svm),
        ("coherent_svm", "coherent", svm),
        ("spectral_svm", "spectral", svm),
        ("full_logistic", "full", logistic),
        ("full_svm", "full", svm),
        ("full_extra_trees", "full", extra_trees),
    ]

    results = []
    predictions = {}

    print("=== ECHOGUARD V2 BENCHMARK ===")

    for name, feature_set, factory in experiments:
        X = matrices[feature_set]

        assert np.isfinite(X).all()

        oof = np.full(len(y), -1, dtype=int)
        coverage = np.zeros(len(y), dtype=int)
        scores = []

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

            model = factory()
            model.fit(X[tr], y[tr])

            pred = model.predict(X[va])

            oof[va] = pred
            coverage[va] += 1

            score = f1_score(
                y[va], pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )

            scores.append(score)

            print(
                f"Fold {fold}: {score:.6f}",
                flush=True,
            )

        assert np.all(coverage == 1)
        assert set(oof).issubset(set(LABELS))

        pooled = f1_score(
            y, oof,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )

        result = {
            "experiment": name,
            "feature_set": feature_set,
            "features": X.shape[1],
            "mean_macro_f1": float(np.mean(scores)),
            "std_macro_f1": float(np.std(scores, ddof=1)),
            "pooled_oof_macro_f1": float(pooled),
        }

        for i, score in enumerate(scores, 1):
            result[f"fold_{i}"] = float(score)

        results.append(result)
        predictions[name] = oof

        print(f"Mean F1: {np.mean(scores):.6f}")
        print(f"Pooled OOF F1: {pooled:.6f}")

    ranking = pd.DataFrame(results).sort_values(
        "mean_macro_f1",
        ascending=False,
    )

    ranking.to_csv(
        destination / "model_comparison.csv",
        index=False,
    )

    oof_frame = meta.copy()

    for name, pred in predictions.items():
        oof_frame[name] = pred

    oof_frame.to_csv(
        destination / "oof_predictions.csv",
        index=False,
    )

    print("\n=== FINAL MODEL RANKING ===")
    print(
        ranking[[
            "experiment",
            "features",
            "mean_macro_f1",
            "std_macro_f1",
            "pooled_oof_macro_f1",
        ]].to_string(index=False)
    )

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
        target_names=[
            "Walking",
            "Sitting down",
            "Standing up",
            "Picking up an object",
            "Drinking",
            "Falling forward",
        ],
        digits=4,
        zero_division=0,
    ))

    print("=== CONFUSION MATRIX ===")
    print(confusion_matrix(y, best_pred, labels=LABELS))

    baseline_score = float(
        ranking.loc[
            ranking.experiment == "baseline_logistic",
            "mean_macro_f1",
        ].iloc[0]
    )

    improvement = (
        float(best["mean_macro_f1"]) - baseline_score
    ) * 100

    print("\n=== IMPROVEMENT SUMMARY ===")
    print(f"V1 baseline: {baseline_score:.6f}")
    print(f"V2 best: {best['mean_macro_f1']:.6f}")
    print(f"Improvement: {improvement:+.2f} percentage points")

    (destination / "best_model.json").write_text(
        json.dumps(best.to_dict(), indent=2, default=str)
    )

    print(f"Elapsed seconds: {time.perf_counter() - start:.2f}")
    print("Subject leakage: 0")
    print("Test data accessed: No")
    print("PASS: V2 benchmark completed.")


if __name__ == "__main__":
    main()
