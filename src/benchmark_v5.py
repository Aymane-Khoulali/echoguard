"""EchoGuard V5: hierarchical binary activity specialists."""

import json
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
)

from lightgbm import LGBMClassifier

from src.features_v2 import ROOT, DATA

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v5"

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


def specialist_trees():
    return ExtraTreesClassifier(
        n_estimators=600,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=SEED,
        n_jobs=4,
    )


def specialist_lgbm():
    return LGBMClassifier(
        objective="binary",
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=15,
        max_depth=5,
        min_child_samples=10,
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


def specialist_svm():
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=10,
            gamma="scale",
            kernel="rbf",
        ),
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
        "full": np.column_stack([
            baseline["X"], v2["X"], v3["X"]
        ]),
        "compact": v3["X"],
    }

    previous = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(ids, previous["sample_ids"])
    assert np.array_equal(y, previous["labels"])
    assert np.array_equal(LABELS, previous["classes"])

    fold_ids = previous["folds"]

    assert set(fold_ids) == set(range(1, 6))

    assert (
        pd.DataFrame({
            "subject": groups,
            "fold": fold_ids,
        }).groupby("subject").fold.nunique() == 1
    ).all()

    general_proba = previous["equal_weight_ensemble"]

    assert general_proba.shape == (len(y), 6)
    assert np.isfinite(general_proba).all()
    assert np.allclose(general_proba.sum(axis=1), 1.0)

    general_pred = LABELS[
        np.argmax(general_proba, axis=1)
    ]

    # Only predictions already assigned to class 4
    # or class 5 are eligible for correction.
    gate = np.isin(general_pred, PAIR)
    true_pair = np.isin(y, PAIR)

    general_pair_proba = general_proba[:, 3:5].copy()

    general_pair_proba /= np.maximum(
        general_pair_proba.sum(axis=1, keepdims=True),
        1e-12,
    )

    print("=== ECHOGUARD V5 SPECIALIST BENCHMARK ===")
    print("Training recordings:", len(y))
    print("Specialist training pool:", true_pair.sum())
    print("Eligible OOF predictions:", gate.sum())
    print("Independent subjects:", len(set(groups)))

    results = []
    predictions = {}
    specialist_outputs = {}

    def evaluate(name, pred):
        assert pred.shape == y.shape
        assert set(pred).issubset(set(LABELS))

        # Protect all other general-model predictions.
        assert np.array_equal(
            pred[~gate], general_pred[~gate]
        )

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
            "pair_errors": int(
                cm[3, 4] + cm[4, 3]
            ),
            "changed_predictions": int(
                np.sum(pred != general_pred)
            ),
            "corrected_predictions": int(
                np.sum(
                    (general_pred != y)
                    & (pred == y)
                )
            ),
            "new_errors": int(
                np.sum(
                    (general_pred == y)
                    & (pred != y)
                )
            ),
        }

        for i, score in enumerate(scores, 1):
            row[f"fold_{i}"] = float(score)

        results.append(row)
        predictions[name] = pred

        print(
            f"{name}: "
            f"F1={row['mean_macro_f1']:.6f} | "
            f"pair errors={row['pair_errors']} | "
            f"corrected={row['corrected_predictions']} | "
            f"new errors={row['new_errors']}"
        )

    evaluate("v4_control", general_pred.copy())

    assert abs(
        results[0]["mean_macro_f1"] - 0.932648
    ) < 1e-5

    experiments = [
        ("trees_full", "full", specialist_trees, True),
        ("trees_compact", "compact", specialist_trees, True),
        ("lgbm_full", "full", specialist_lgbm, True),
        ("lgbm_compact", "compact", specialist_lgbm, True),
        ("svm_full", "full", specialist_svm, False),
        ("svm_compact", "compact", specialist_svm, False),
    ]

    for name, feature_set, factory, soft in experiments:
        X = matrices[feature_set]

        probabilities = np.full((len(y), 2), np.nan)
        coverage = np.zeros(len(y), dtype=int)

        print(
            f"\n--- {name}: {X.shape[1]} features ---",
            flush=True,
        )

        for fold in range(1, 6):
            tr = np.flatnonzero(
                (fold_ids != fold) & true_pair
            )

            va = np.flatnonzero(
                fold_ids == fold
            )

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[tr]) == {4, 5}

            model = factory()
            model.fit(X[tr], y[tr])

            assert np.array_equal(
                model.classes_, PAIR
            )

            if soft:
                p = model.predict_proba(X[va])
            else:
                # Hard SVM decisions encoded as
                # one-hot votes, not calibrated probabilities.
                labels = model.predict(X[va])
                p = (labels[:, None] == PAIR).astype(float)

            probabilities[va] = p
            coverage[va] += 1

            binary_val = true_pair[va]

            binary_pred = PAIR[
                np.argmax(p[binary_val], axis=1)
            ]

            binary_f1 = f1_score(
                y[va][binary_val],
                binary_pred,
                labels=PAIR,
                average="macro",
                zero_division=0,
            )

            print(
                f"Fold {fold}: "
                f"binary F1={binary_f1:.6f}",
                flush=True,
            )

        assert np.all(coverage == 1)
        assert np.isfinite(probabilities).all()
        assert np.allclose(
            probabilities.sum(axis=1), 1.0
        )

        specialist_outputs[name] = probabilities

        # Test predefined blend weights for the
        # probabilistic tree specialists.
        # SVM is evaluated only as a hard replacement.
        weights = [0.5, 1.0] if soft else [1.0]

        for weight in weights:
            combined = (
                (1 - weight) * general_pair_proba
                + weight * probabilities
            )

            pred = general_pred.copy()

            pred[gate] = PAIR[
                np.argmax(combined[gate], axis=1)
            ]

            evaluate(
                f"{name}_weight_{weight}",
                pred,
            )

    # Fixed ensemble of complementary specialists.
    specialist_ensemble = (
        specialist_outputs["trees_full"]
        + specialist_outputs["lgbm_compact"]
    ) / 2

    specialist_outputs["specialist_ensemble"] = (
        specialist_ensemble
    )

    for weight in [0.5, 1.0]:
        combined = (
            (1 - weight) * general_pair_proba
            + weight * specialist_ensemble
        )

        pred = general_pred.copy()

        pred[gate] = PAIR[
            np.argmax(combined[gate], axis=1)
        ]

        evaluate(
            f"specialist_ensemble_weight_{weight}",
            pred,
        )

    ranking = pd.DataFrame(results).sort_values(
        "mean_macro_f1",
        ascending=False,
    )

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
        DEST / "specialist_oof_outputs.npz",
        sample_ids=ids,
        labels=y,
        folds=fold_ids,
        classes=PAIR,
        **specialist_outputs,
    )

    print("\n=== FINAL MODEL RANKING ===")

    print(ranking[[
        "experiment",
        "mean_macro_f1",
        "std_macro_f1",
        "picking_f1",
        "drinking_f1",
        "pair_errors",
        "corrected_predictions",
        "new_errors",
    ]].to_string(index=False))

    best = ranking.iloc[0]
    best_pred = predictions[best["experiment"]]

    print("\n=== BEST MODEL ===")
    print(best["experiment"])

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

    control = results[0]

    print("\n=== IMPROVEMENT SUMMARY ===")

    print(
        f"V4 control: "
        f"{control['mean_macro_f1']:.6f}"
    )

    print(
        f"V5 best: "
        f"{best['mean_macro_f1']:.6f}"
    )

    print(
        f"Improvement: "
        f"{100 * (best['mean_macro_f1'] - control['mean_macro_f1']):+.2f} pp"
    )

    print("V4 pair errors:", control["pair_errors"])
    print("V5 pair errors:", best["pair_errors"])
    print("Corrected predictions:", best["corrected_predictions"])
    print("New errors:", best["new_errors"])

    print("Non-gated predictions changed: 0")

    (DEST / "best_model.json").write_text(
        json.dumps(best.to_dict(), indent=2, default=str)
    )

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter() - start:.2f}"
    )

    print("Subject leakage: 0")
    print("Test data accessed: No")
    print("PASS: V5 specialist benchmark completed.")


if __name__ == "__main__":
    main()
