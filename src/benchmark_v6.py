"""EchoGuard V6: joint features and specialist selection."""

import json
import time

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectPercentile,
    f_classif,
)
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.features_v2 import ROOT, DATA

from src.benchmark_v5 import (
    specialist_lgbm,
    specialist_trees,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v6"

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


def selected_lgbm():
    # Both selection stages are fitted only
    # on the specialist training fold.
    return make_pipeline(
        VarianceThreshold(),
        SelectPercentile(
            score_func=f_classif,
            percentile=50,
        ),
        specialist_lgbm(),
    )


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
            "features_v6/train_features.npz",
        ]
    ]

    for cache in caches:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.isfinite(cache["X"]).all()

    X0, X2, X3, X6 = [
        cache["X"] for cache in caches
    ]

    assert np.array_equal(y, caches[0]["y"])

    matrices = {
        "compact": X3,
        "joint_only": X6,
        "compact_joint": np.column_stack([X3, X6]),
        "full_joint": np.column_stack([
            X0, X2, X3, X6
        ]),
    }

    previous = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    old_specialists = np.load(
        OUTPUT / "benchmark_v5/specialist_oof_outputs.npz",
        allow_pickle=False,
    )

    fold_ids = previous["folds"]

    for cache in [previous, old_specialists]:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.array_equal(y, cache["labels"])
        assert np.array_equal(fold_ids, cache["folds"])

    assert np.array_equal(previous["classes"], LABELS)
    assert np.array_equal(old_specialists["classes"], PAIR)

    assert set(fold_ids) == set(range(1, 6))

    assert (
        pd.DataFrame({
            "subject": groups,
            "fold": fold_ids,
        }).groupby("subject").fold.nunique() == 1
    ).all()

    general = previous["equal_weight_ensemble"]

    general_pred = LABELS[np.argmax(general, axis=1)]

    gate = np.isin(general_pred, PAIR)
    true_pair = np.isin(y, PAIR)

    general_pair = general[:, 3:5].copy()

    general_pair /= np.maximum(
        general_pair.sum(axis=1, keepdims=True),
        1e-12,
    )

    results = []
    predictions = {}
    specialist_outputs = {}

    def evaluate(name, specialist=None, weight=0.5):
        pred = general_pred.copy()

        if specialist is not None:
            assert specialist.shape == (len(y), 2)
            assert np.isfinite(specialist).all()
            assert np.allclose(
                specialist.sum(axis=1), 1
            )

            blended = (
                (1 - weight) * general_pair
                + weight * specialist
            )

            pred[gate] = PAIR[
                np.argmax(blended[gate], axis=1)
            ]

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

        print(
            f"{name}: "
            f"F1={row['mean_macro_f1']:.6f} | "
            f"pair errors={row['pair_errors']}",
            flush=True,
        )

        return row

    print("=== ECHOGUARD V6 BENCHMARK ===")

    evaluate("v4_control")

    control = evaluate(
        "v5_control",
        old_specialists["lgbm_compact"],
    )

    assert abs(
        control["mean_macro_f1"] - 0.937862
    ) < 1e-5

    evaluate(
        "v5_ensemble_control",
        old_specialists["specialist_ensemble"],
    )

    experiments = [
        ("joint_lgbm", "joint_only", specialist_lgbm),
        ("joint_trees", "joint_only", specialist_trees),
        ("compact_joint_lgbm", "compact_joint", specialist_lgbm),
        ("compact_joint_trees", "compact_joint", specialist_trees),
        ("compact_joint_selected", "compact_joint", selected_lgbm),
        ("full_joint_selected", "full_joint", selected_lgbm),
    ]

    for name, feature_set, factory in experiments:
        X = matrices[feature_set]

        print(
            f"\n--- {name}: {X.shape[1]} features ---",
            flush=True,
        )

        oof = np.full((len(y), 2), np.nan)
        coverage = np.zeros(len(y), dtype=int)

        for fold in range(1, 6):
            tr = np.flatnonzero(
                (fold_ids != fold) & true_pair
            )

            va = np.flatnonzero(fold_ids == fold)

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[tr]) == {4, 5}

            model = factory()
            model.fit(X[tr], y[tr])

            assert np.array_equal(model.classes_, PAIR)

            oof[va] = model.predict_proba(X[va])
            coverage[va] += 1

            mask = true_pair[va]

            binary_pred = PAIR[
                np.argmax(oof[va][mask], axis=1)
            ]

            score = f1_score(
                y[va][mask],
                binary_pred,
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

        specialist_outputs[name] = oof

        evaluate(name, oof, weight=0.5)

    # Prespecified fusion of complementary specialists.
    # No optimized weights or test-based decisions.
    hybrid = (
        old_specialists["lgbm_compact"]
        + specialist_outputs["compact_joint_lgbm"]
        + specialist_outputs["compact_joint_trees"]
    ) / 3

    specialist_outputs["v6_hybrid"] = hybrid

    evaluate("v6_hybrid", hybrid, weight=0.5)

    ranking = pd.DataFrame(results).sort_values(
        "mean_macro_f1", ascending=False
    )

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
        "total_errors",
    ]].to_string(index=False))

    best = ranking.iloc[0]
    pred = predictions[best["experiment"]]

    print("\n=== BEST MODEL ===")
    print(best["experiment"])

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
    print(
        f"V5 control: "
        f"{control['mean_macro_f1']:.6f}"
    )
    print(
        f"V6 best: "
        f"{best['mean_macro_f1']:.6f}"
    )
    print(
        f"Improvement: "
        f"{100*(best['mean_macro_f1']-control['mean_macro_f1']):+.2f} pp"
    )
    print("V5 pair errors:", control["pair_errors"])
    print("V6 pair errors:", best["pair_errors"])

    (DEST / "best_model.json").write_text(
        json.dumps(best.to_dict(), indent=2, default=str)
    )

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("Non-gated predictions changed: 0")
    print("Subject leakage: 0")
    print("Test data accessed: No")
    print("PASS: V6 benchmark completed.")


if __name__ == "__main__":
    main()
