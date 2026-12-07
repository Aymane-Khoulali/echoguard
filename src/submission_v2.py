"""EchoGuard V2: first competitive submission."""

from pathlib import Path
from collections import Counter
import hashlib
import json
import time

import numpy as np
import pandas as pd

from src.validation_v1 import baseline_features
from src.features_v2 import extract_features
from src.benchmark_v2 import svm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

DEST = OUTPUT / "submission_v2"

LABELS = [1, 2, 3, 4, 5, 6]


def main():
    start = time.perf_counter()

    DEST.mkdir(parents=True, exist_ok=True)

    train_meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    test_meta = pd.read_csv(
        DATA / "test/metadata.csv"
    )

    sample = pd.read_csv(
        DATA / "sample_submission.csv"
    )

    params = json.loads(
        (DATA / "radar_params.json").read_text()
    )

    nts = params["samples_per_chirp"]
    prf = 1.0 / params["chirp_duration_s"]

    print("=== ECHOGUARD V2 SUBMISSION ===")

    # Load previously validated training features.
    baseline = np.load(
        OUTPUT / "validation_v1/baseline_train_features.npz",
        allow_pickle=False,
    )

    advanced = np.load(
        OUTPUT / "features_v2/train_features.npz",
        allow_pickle=False,
    )

    train_ids = train_meta.sample_id.to_numpy(dtype=str)

    assert np.array_equal(
        train_ids, baseline["sample_ids"]
    )

    assert np.array_equal(
        train_ids, advanced["sample_ids"]
    )

    y = train_meta.label.to_numpy()

    assert np.array_equal(y, baseline["y"])

    feature_names = advanced["feature_names"]

    X_train = np.column_stack([
        baseline["X"],
        advanced["X"],
    ])

    assert X_train.shape == (1331, 486)
    assert np.isfinite(X_train).all()

    print("Training matrix:", X_train.shape)

    # Train exclusively on labelled training data.
    model = svm()
    model.fit(X_train, y)

    print("PASS: Full SVM trained on all training subjects.")

    # Apply fixed, recording-specific transformations
    # to the test data. No fitting or adaptation.
    print("\n=== TEST FEATURE EXTRACTION ===")

    baseline_rows = []
    advanced_rows = []

    for i, sample_id in enumerate(
        test_meta.sample_id, 1
    ):
        path = (
            DATA / "test/radar"
            / f"{sample_id}.npy"
        )

        baseline_rows.append(
            baseline_features(path, nts, prf)
        )

        features = extract_features(path)

        assert list(features) == list(feature_names), (
            "Training/test feature schema mismatch"
        )

        advanced_rows.append([
            features[name]
            for name in feature_names
        ])

        if i % 50 == 0 or i == len(test_meta):
            print(
                f"[{i}/{len(test_meta)}] processed",
                flush=True,
            )

    X0_test = np.asarray(baseline_rows)
    X2_test = np.asarray(
        advanced_rows, dtype=np.float32
    )

    X_test = np.column_stack([
        X0_test,
        X2_test,
    ])

    assert X_test.shape == (421, 486)
    assert np.isfinite(X_test).all()

    print("Test matrix:", X_test.shape)
    print("Non-finite values: 0")

    # Cache the fixed features locally for reuse.
    np.savez_compressed(
        DEST / "test_features.npz",
        X_baseline=X0_test,
        X_advanced=X2_test,
        feature_names=feature_names,
        sample_ids=test_meta.sample_id.to_numpy(dtype=str),
    )

    # Generate final predictions.
    predictions = model.predict(X_test).astype(int)

    assert len(predictions) == 421
    assert set(predictions).issubset(set(LABELS))

    result = pd.DataFrame({
        "sample_id": test_meta.sample_id,
        "label": predictions,
    })

    assert result.sample_id.is_unique
    assert sample.sample_id.is_unique

    assert set(result.sample_id) == set(sample.sample_id)

    # Preserve the exact sample submission order.
    submission = (
        result.set_index("sample_id")
        .loc[sample.sample_id]
        .reset_index()
    )

    assert list(submission.columns) == [
        "sample_id", "label"
    ]

    assert len(submission) == 421

    assert np.array_equal(
        submission.sample_id.to_numpy(),
        sample.sample_id.to_numpy(),
    )

    assert submission.label.notna().all()

    path = DEST / "submission.csv"

    submission.to_csv(path, index=False)

    print("\n=== SUBMISSION AUDIT ===")
    print("Columns:", list(submission.columns))
    print("Rows:", len(submission))
    print("Duplicate IDs:", submission.sample_id.duplicated().sum())
    print("Missing IDs: 0")
    print("Unexpected IDs: 0")
    print("Invalid labels: 0")

    print("\n=== PREDICTION DISTRIBUTION ===")

    for label, count in sorted(
        Counter(predictions).items()
    ):
        print(f"Class {label}: {count}")

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    manifest = {
        "version": "v2",
        "model": "full_svm",
        "kernel": "rbf",
        "C": 10,
        "gamma": "scale",
        "features": 486,
        "training_recordings": 1331,
        "training_subjects": int(
            train_meta.subject_id.nunique()
        ),
        "test_recordings": 421,
        "cv_mean_macro_f1": 0.886663,
        "cv_pooled_oof_macro_f1": 0.887048,
        "fitted_on_test_data": False,
        "submission_sha256": digest,
        "elapsed_seconds": time.perf_counter() - start,
    }

    (DEST / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Model: Full SVM")
    print("Fitted on test data: No")
    print("SHA256:", digest)
    print("Submission:", path)
    print(f"Elapsed seconds: {time.perf_counter() - start:.2f}")

    print("\nPASS: V2 submission ready.")


if __name__ == "__main__":
    main()
