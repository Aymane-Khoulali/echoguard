"""EchoGuard: frozen candidate robustness evaluation."""

import json
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA

from src.benchmark_v4 import (
    extra_trees,
    catboost,
    lightgbm,
)

from src.benchmark_v5 import (
    specialist_lgbm,
    specialist_trees,
)

from src.benchmark_v7 import refine
from src.benchmark_v8 import shape_svm

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "robustness_v1"

SEED = 2027
LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

ORIGINAL_SCORES = {
    "v4": 0.932648,
    "v5": 0.937862,
    "v5_ensemble": 0.937809,
    "v8": 0.939920,
}


def checked_proba(model, X, classes):
    assert np.array_equal(model.classes_, classes)

    p = model.predict_proba(X)

    assert p.shape == (len(X), len(classes))
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1.0)

    return p


def main():
    start = time.perf_counter()

    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()

    assert len(y) == 1331
    assert len(set(groups)) == 80
    assert set(y) == set(LABELS)

    paths = [
        "validation_v1/baseline_train_features.npz",
        "features_v2/train_features.npz",
        "features_v3/train_features.npz",
        "features_v8/train_features.npz",
    ]

    caches = [
        np.load(OUTPUT / path, allow_pickle=False)
        for path in paths
    ]

    for cache in caches:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.isfinite(cache["X"]).all()

    assert np.array_equal(y, caches[0]["y"])

    X0, X2, X3, X8 = [
        cache["X"] for cache in caches
    ]

    X_full = np.column_stack([X0, X2, X3])

    assert X_full.shape == (1331, 766)
    assert X3.shape == (1331, 280)
    assert X8.shape == (1331, 992)

    cv = GroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(cv.split(X_full, y, groups))

    # Ensure the new partition differs from the
    # original development partition.

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(ids, original["sample_ids"])

    old_folds = original["folds"]

    old_partition = {
        frozenset(groups[old_folds == f])
        for f in range(1, 6)
    }

    new_partition = {
        frozenset(groups[va])
        for _, va in splits
    }

    assert new_partition != old_partition

    names = list(ORIGINAL_SCORES)

    oof = {
        name: np.full(len(y), -1, dtype=int)
        for name in names
    }

    coverage = np.zeros(len(y), dtype=int)
    fold_ids = np.full(len(y), -1, dtype=int)

    rows = []

    print("=== ECHOGUARD ROBUSTNESS VALIDATION ===")
    print("Seed:", SEED)
    print("Training recordings:", len(y))
    print("Independent subjects:", len(set(groups)))
    print("New subject partition: YES")
    print("Candidate configurations: FROZEN")

    for fold, (tr, va) in enumerate(splits, 1):
        fold_start = time.perf_counter()

        assert not (
            set(groups[tr]) & set(groups[va])
        )

        assert set(y[tr]) == set(LABELS)
        assert set(y[va]) == set(LABELS)

        print(f"\n=== FOLD {fold}/5 ===", flush=True)
        print("Training subjects:", len(set(groups[tr])))
        print("Validation subjects:", len(set(groups[va])))

        # Refit all three general classifiers.
        # No reuse of old OOF predictions.

        general_probabilities = []

        factories = {
            "Extra Trees": extra_trees,
            "CatBoost": lambda: catboost(5),
            "LightGBM": lightgbm,
        }

        for name, factory in factories.items():
            print(f"Training {name}...", flush=True)

            model = factory()
            model.fit(X_full[tr], y[tr])

            general_probabilities.append(
                checked_proba(
                    model, X_full[va], LABELS
                )
            )

        general = np.mean(
            general_probabilities, axis=0
        )

        # Fit specialists exclusively on the labelled
        # class 4/5 recordings of the training fold.

        pair_tr = tr[np.isin(y[tr], PAIR)]

        assert set(y[pair_tr]) == {4, 5}

        assert not (
            set(groups[pair_tr]) & set(groups[va])
        )

        compact_model = specialist_lgbm()

        compact_model.fit(
            X3[pair_tr], y[pair_tr]
        )

        compact_p = checked_proba(
            compact_model, X3[va], PAIR
        )

        trees_model = specialist_trees()

        trees_model.fit(
            X_full[pair_tr], y[pair_tr]
        )

        trees_p = checked_proba(
            trees_model, X_full[va], PAIR
        )

        specialist_ensemble = (
            compact_p + trees_p
        ) / 2

        # Calibrate the shape SVM on grouped
        # inner folds of the outer training data.

        shape_model = shape_svm(
            X8[pair_tr],
            y[pair_tr],
            groups[pair_tr],
        )

        shape_p = checked_proba(
            shape_model, X8[va], PAIR
        )

        predictions = {
            "v4": LABELS[
                np.argmax(general, axis=1)
            ],
            "v5": refine(
                general, compact_p, weight=0.5
            ),
            "v5_ensemble": refine(
                general,
                specialist_ensemble,
                weight=0.5,
            ),
            "v8": refine(
                general, shape_p, weight=0.5
            ),
        }

        for name, pred in predictions.items():
            oof[name][va] = pred

            score = f1_score(
                y[va], pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )

            rows.append({
                "model": name,
                "fold": fold,
                "macro_f1": float(score),
                "validation_subjects": len(
                    set(groups[va])
                ),
            })

            print(f"{name}: F1={score:.6f}")

        fold_ids[va] = fold
        coverage[va] += 1

        print(
            f"Fold duration: "
            f"{time.perf_counter()-fold_start:.2f}s",
            flush=True,
        )

    assert np.all(coverage == 1)

    fold_results = pd.DataFrame(rows)

    fold_results.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary = []

    for name in names:
        pred = oof[name]

        assert set(pred).issubset(set(LABELS))

        scores = fold_results.loc[
            fold_results.model == name,
            "macro_f1",
        ]

        cm = confusion_matrix(
            y, pred, labels=LABELS
        )

        per_class = f1_score(
            y, pred,
            labels=LABELS,
            average=None,
            zero_division=0,
        )

        summary.append({
            "model": name,
            "original_cv": ORIGINAL_SCORES[name],
            "new_cv": float(scores.mean()),
            "new_std": float(scores.std(ddof=1)),
            "worst_fold": float(scores.min()),
            "pooled_f1": float(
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
            "pair_errors": int(cm[3, 4] + cm[4, 3]),
            "total_errors": int(np.sum(y != pred)),
        })

    ranking = pd.DataFrame(summary).sort_values(
        "new_cv", ascending=False
    )

    ranking.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    frame = meta.copy()
    frame["fold"] = fold_ids

    for name, pred in oof.items():
        frame[name] = pred

    frame.to_csv(
        DEST / "oof_predictions.csv", index=False
    )

    print("\n=== ROBUSTNESS MODEL RANKING ===")
    print(ranking.to_string(index=False))

    # Site-level diagnostics on unseen subjects.
    # This is not a leave-one-site-out experiment.

    print("\n=== SITE ROBUSTNESS ===")

    site_rows = []

    for site, subset in frame.groupby("site"):
        row = {
            "site": site,
            "samples": len(subset),
        }

        for name in names:
            row[name] = f1_score(
                subset.label,
                subset[name],
                labels=sorted(subset.label.unique()),
                average="macro",
                zero_division=0,
            )

        site_rows.append(row)

    site_metrics = pd.DataFrame(site_rows)

    print(site_metrics.to_string(index=False))

    site_metrics.to_csv(
        DEST / "site_metrics.csv", index=False
    )

    manifest = {
        "seed": SEED,
        "models": names,
        "folds": 5,
        "subject_overlap": 0,
        "oof_coverage": 1.0,
        "test_data_accessed": False,
        "elapsed_seconds": (
            time.perf_counter() - start
        ),
    }

    (DEST / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Subject leakage: 0")
    print("OOF coverage: 100%")
    print("Test data accessed: No")

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: Robustness evaluation completed.")


if __name__ == "__main__":
    main()
