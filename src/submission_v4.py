"""EchoGuard V4: validated three-model ensemble submission."""

import hashlib
import json
import time

import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
from src.features_v3 import extract_features_v3

from src.benchmark_v4 import (
    extra_trees,
    catboost,
    lightgbm,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "submission_v4"

LABELS = np.arange(1, 7)


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train/metadata.csv")
    test = pd.read_csv(DATA / "test/metadata.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")

    print("=== ECHOGUARD V4 SUBMISSION ===")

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

    train_ids = train.sample_id.to_numpy(dtype=str)

    for cache in [baseline, v2, v3]:
        assert np.array_equal(
            train_ids, cache["sample_ids"]
        )
        assert np.isfinite(cache["X"]).all()

    y = train.label.to_numpy()

    assert np.array_equal(y, baseline["y"])
    assert set(y) == set(LABELS)

    X_train = np.column_stack([
        baseline["X"],
        v2["X"],
        v3["X"],
    ])

    assert X_train.shape == (1331, 766)

    print("Training matrix:", X_train.shape)

    # Reuse previously validated test features.

    cached_test = np.load(
        OUTPUT / "submission_v2/test_features.npz",
        allow_pickle=False,
    )

    test_ids = test.sample_id.to_numpy(dtype=str)

    assert np.array_equal(
        test_ids, cached_test["sample_ids"]
    )

    assert np.array_equal(
        v2["feature_names"],
        cached_test["feature_names"],
    )

    X0_test = cached_test["X_baseline"]
    X2_test = cached_test["X_advanced"]

    assert X0_test.shape == (421, 16)
    assert X2_test.shape == (421, 470)

    print("PASS: Cached baseline and V2 features aligned.")

    # Apply fixed V3 transformations to each test
    # recording independently. No fitting on test data.

    names = v3["feature_names"]
    rows = []

    print("\n=== V3 TEST FEATURE EXTRACTION ===")

    for i, sample_id in enumerate(test.sample_id, 1):
        path = (
            DATA / "test/radar"
            / f"{sample_id}.npy"
        )

        features = extract_features_v3(path)

        assert list(features) == list(names)

        rows.append([
            features[name] for name in names
        ])

        if i % 50 == 0 or i == len(test):
            print(
                f"[{i}/{len(test)}] processed",
                flush=True,
            )

    X3_test = np.asarray(rows, dtype=np.float32)

    assert X3_test.shape == (421, 280)

    np.savez_compressed(
        DEST / "test_features_v3.npz",
        X=X3_test,
        sample_ids=test_ids,
        feature_names=names,
    )

    X_test = np.column_stack([
        X0_test,
        X2_test,
        X3_test,
    ])

    assert X_test.shape == (421, 766)
    assert np.isfinite(X_test).all()
    assert np.isfinite(X_train).all()

    print("Test matrix:", X_test.shape)
    print("Non-finite values: 0")

    # Exact model factories from the V4 benchmark.

    factories = {
        "extra_trees": extra_trees,
        "catboost_d5": lambda: catboost(5),
        "lightgbm_full": lightgbm,
    }

    probabilities = {}

    print("\n=== FINAL MODEL TRAINING ===")

    for name, factory in factories.items():
        model_start = time.perf_counter()

        print(f"Training {name}...", flush=True)

        model = factory()
        model.fit(X_train, y)

        assert np.array_equal(
            model.classes_, LABELS
        )

        proba = model.predict_proba(X_test)

        assert proba.shape == (421, 6)
        assert np.isfinite(proba).all()
        assert np.allclose(proba.sum(axis=1), 1.0)

        probabilities[name] = proba

        print(
            f"PASS: {name} | "
            f"{time.perf_counter()-model_start:.2f}s",
            flush=True,
        )

    # Exact equal-weight ensemble evaluated in V4.

    ensemble = (
        probabilities["extra_trees"]
        + probabilities["catboost_d5"]
        + probabilities["lightgbm_full"]
    ) / 3.0

    assert np.allclose(ensemble.sum(axis=1), 1.0)

    predictions = LABELS[
        np.argmax(ensemble, axis=1)
    ]

    np.savez_compressed(
        DEST / "test_probabilities.npz",
        sample_ids=test_ids,
        classes=LABELS,
        ensemble=ensemble,
        **probabilities,
    )

    result = pd.DataFrame({
        "sample_id": test.sample_id,
        "label": predictions.astype(int),
    })

    assert result.sample_id.is_unique
    assert sample.sample_id.is_unique
    assert set(result.sample_id) == set(sample.sample_id)

    submission = (
        result.set_index("sample_id")
        .loc[sample.sample_id]
        .reset_index()
    )

    assert list(submission.columns) == [
        "sample_id", "label"
    ]

    assert len(submission) == 421
    assert submission.label.notna().all()
    assert set(submission.label).issubset(set(LABELS))

    assert np.array_equal(
        submission.sample_id.to_numpy(),
        sample.sample_id.to_numpy(),
    )

    path = DEST / "submission.csv"
    submission.to_csv(path, index=False)

    ranking = pd.read_csv(
        OUTPUT / "benchmark_v4/model_comparison.csv"
    )

    verified = ranking.loc[
        ranking.experiment == "equal_weight_ensemble"
    ].iloc[0]

    cv_score = float(verified.mean_macro_f1)

    assert abs(cv_score - 0.932648) < 1e-5

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    manifest = {
        "version": "v4",
        "model": "equal_weight_ensemble",
        "components": list(factories),
        "weights": {
            name: 1 / 3 for name in factories
        },
        "features": 766,
        "training_recordings": len(train),
        "training_subjects": train.subject_id.nunique(),
        "test_recordings": len(test),
        "cv_mean_macro_f1": cv_score,
        "cv_pooled_oof_macro_f1": float(
            verified.pooled_oof_macro_f1
        ),
        "fitted_on_test_data": False,
        "submission_sha256": digest,
        "elapsed_seconds": time.perf_counter() - start,
    }

    (DEST / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str)
    )

    print("\n=== SUBMISSION AUDIT ===")
    print("Columns:", list(submission.columns))
    print("Rows:", len(submission))
    print("Duplicate IDs:", submission.sample_id.duplicated().sum())
    print("Missing IDs: 0")
    print("Unexpected IDs: 0")
    print("Invalid labels: 0")

    print("\n=== FINAL VERIFICATION ===")
    print("Model: Equal-weight ensemble")
    print("Local CV Macro F1:", cv_score)
    print("Fitted on test data: No")
    print("SHA256:", digest)
    print("Submission:", path)
    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("PASS: V4 submission ready.")


if __name__ == "__main__":
    main()
