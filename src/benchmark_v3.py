"""EchoGuard V3: multi-resolution feature benchmark."""

import json
import time

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.features_v2 import ROOT, DATA

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v3"

SEED = 42
LABELS = [1, 2, 3, 4, 5, 6]

ACTIVITIES = [
    "Walking",
    "Sitting down",
    "Standing up",
    "Picking up an object",
    "Drinking",
    "Falling forward",
]


def make_svm(c=10, gamma="scale"):
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=c,
            gamma=gamma,
            kernel="rbf",
        ),
    )


def make_extra_trees():
    return ExtraTreesClassifier(
        n_estimators=600,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=SEED,
        n_jobs=4,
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

    X0 = baseline["X"]
    X2 = v2["X"]
    X3 = v3["X"]

    assert X0.shape == (1331, 16)
    assert X2.shape == (1331, 470)
    assert X3.shape == (1331, 280)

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

    matrices = {
        "v2": np.column_stack([X0, X2]),
        "v3_only": X3,
        "baseline_v3": np.column_stack([X0, X3]),
        "fusion": np.column_stack([X0, X2, X3]),
    }

    # Identical V2 SVM retained as the control.
    experiments = [
        (
            "v2_control",
            "v2",
            lambda: make_svm(10),
        ),
        (
            "v3_only_svm",
            "v3_only",
            lambda: make_svm(10),
        ),
        (
            "baseline_v3_svm",
            "baseline_v3",
            lambda: make_svm(10),
        ),
        (
            "fusion_svm_c1",
            "fusion",
            lambda: make_svm(1),
        ),
        (
            "fusion_svm_c3",
            "fusion",
            lambda: make_svm(3),
        ),
        (
            "fusion_svm_c10",
            "fusion",
            lambda: make_svm(10),
        ),
        (
            "fusion_svm_c30",
            "fusion",
            lambda: make_svm(30),
        ),
        (
            "fusion_svm_c100",
            "fusion",
            lambda: make_svm(100),
        ),
        (
            "fusion_svm_gamma_low",
            "fusion",
            lambda: make_svm(10, 0.0005),
        ),
        (
            "fusion_svm_gamma_high",
            "fusion",
            lambda: make_svm(10, 0.004),
        ),
        (
            "fusion_extra_trees",
            "fusion",
            make_extra_trees,
        ),
    ]

    results = []
    predictions = {}

    print("=== ECHOGUARD V3 BENCHMARK ===")
    print("Training recordings:", len(y))
    print("Subjects:", len(set(groups)))
    print("Experiments:", len(experiments))

    for name, feature_set, factory in experiments:
        X = matrices[feature_set]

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
            assert set(y[va]) == set(LABELS)

            model = factory()
            model.fit(X[tr], y[tr])

            pred = model.predict(X[va])

            oof[va] = pred
            coverage[va] += 1

            score = f1_score(
                y[va],
                pred,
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

        per_class = f1_score(
            y, oof,
            labels=LABELS,
            average=None,
            zero_division=0,
        )

        cm = confusion_matrix(y, oof, labels=LABELS)

        result = {
            "experiment": name,
            "feature_set": feature_set,
            "features": X.shape[1],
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
        predictions[name] = oof

        print(f"Mean F1: {np.mean(scores):.6f}")
        print(f"Pooled F1: {pooled:.6f}")
        print(f"Picking F1: {per_class[3]:.6f}")
        print(f"Drinking F1: {per_class[4]:.6f}")
        print(
            "Picking/drinking confusions:",
            cm[3, 4] + cm[4, 3],
        )

    ranking = pd.DataFrame(results).sort_values(
        "mean_macro_f1",
        ascending=False,
    )

    ranking.to_csv(
        DEST / "model_comparison.csv",
        index=False,
    )

    oof_frame = meta.copy()
    oof_frame["fold"] = fold_ids

    for name, pred in predictions.items():
        oof_frame[name] = pred

    oof_frame.to_csv(
        DEST / "oof_predictions.csv",
        index=False,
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

    control = ranking.loc[
        ranking.experiment == "v2_control"
    ].iloc[0]

    assert abs(
        float(control["mean_macro_f1"]) - 0.886663
    ) < 1e-5, "V2 control failed to reproduce"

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

    best_cm = confusion_matrix(
        y, best_pred, labels=LABELS
    )

    print(best_cm)

    pd.DataFrame(
        best_cm,
        index=ACTIVITIES,
        columns=ACTIVITIES,
    ).to_csv(DEST / "confusion_matrix.csv")

    improvement = (
        float(best["mean_macro_f1"])
        - float(control["mean_macro_f1"])
    ) * 100

    print("\n=== IMPROVEMENT SUMMARY ===")

    print(f"V2 control: {control['mean_macro_f1']:.6f}")
    print(f"V3 best: {best['mean_macro_f1']:.6f}")
    print(f"Improvement: {improvement:+.2f} pp")

    print(
        "V2 picking/drinking errors:",
        control["picking_drinking_errors"],
    )

    print(
        "V3 best picking/drinking errors:",
        best["picking_drinking_errors"],
    )

    (DEST / "best_model.json").write_text(
        json.dumps(best.to_dict(), indent=2, default=str)
    )

    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("Subject leakage: 0")
    print("Test data accessed: No")
    print("PASS: V3 benchmark completed.")


if __name__ == "__main__":
    main()
