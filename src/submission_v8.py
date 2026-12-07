"""EchoGuard V8: robust shape-specialist submission."""

import hashlib
import json
import time

import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
from src.features_v8 import extract_features_v8
from src.benchmark_v8 import shape_svm
from src.benchmark_v7 import refine

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "submission_v8"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train/metadata.csv")
    test = pd.read_csv(DATA / "test/metadata.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")

    train_ids = train.sample_id.to_numpy(dtype=str)
    test_ids = test.sample_id.to_numpy(dtype=str)

    y = train.label.to_numpy()
    groups = train.subject_id.to_numpy()

    print("=== ECHOGUARD V8 SUBMISSION ===")

    # Reuse deterministic training shape features.
    cache = np.load(
        OUTPUT / "features_v8/train_features.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        train_ids, cache["sample_ids"]
    )

    X_train = cache["X"]
    names = cache["feature_names"]

    assert X_train.shape == (1331, 992)
    assert np.isfinite(X_train).all()

    print("Training shape matrix:", X_train.shape)

    # Reuse the exact general ensemble probabilities
    # generated for submission V4.
    previous = np.load(
        OUTPUT / "submission_v4/test_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        test_ids, previous["sample_ids"]
    )

    assert np.array_equal(
        previous["classes"], LABELS
    )

    general = previous["ensemble"]

    assert general.shape == (421, 6)
    assert np.isfinite(general).all()
    assert np.allclose(general.sum(axis=1), 1)

    general_pred = LABELS[
        np.argmax(general, axis=1)
    ]

    # Verify cached probabilities reproduce V4 CSV.
    v4_csv = pd.read_csv(
        OUTPUT / "submission_v4/submission.csv"
    )

    assert v4_csv.sample_id.is_unique
    assert set(v4_csv.sample_id) == set(test.sample_id)

    v4_aligned = (
        v4_csv.set_index("sample_id")
        .loc[test.sample_id, "label"]
        .to_numpy()
    )

    assert np.array_equal(
        general_pred, v4_aligned
    )

    print("PASS: V4 probabilities reproduce V4 submission.")

    # Fixed per-record test feature extraction.
    # No transformations are fitted on test data.
    rows = []

    print("\n=== V8 TEST SHAPE EXTRACTION ===")

    for i, sample_id in enumerate(test.sample_id, 1):
        features = extract_features_v8(
            DATA / "test/radar" / f"{sample_id}.npy"
        )

        assert list(features) == list(names)

        rows.append([
            features[name] for name in names
        ])

        if i % 50 == 0 or i == len(test):
            print(
                f"[{i}/{len(test)}] processed",
                flush=True,
            )

    X_test = np.asarray(rows, dtype=np.float32)

    assert X_test.shape == (421, 992)
    assert np.isfinite(X_test).all()

    np.savez_compressed(
        DEST / "test_shape_features.npz",
        X=X_test,
        feature_names=names,
        sample_ids=test_ids,
    )

    print("Test shape matrix:", X_test.shape)

    # Train the exact V8 binary specialist.
    pair_mask = np.isin(y, PAIR)

    assert pair_mask.sum() == 472
    assert set(y[pair_mask]) == {4, 5}

    print("\n=== SPECIALIST TRAINING ===")
    print("Training recordings:", pair_mask.sum())
    print(
        "Training subjects:",
        len(set(groups[pair_mask])),
    )
    print("Calibration: grouped four-fold sigmoid")

    model = shape_svm(
        X_train[pair_mask],
        y[pair_mask],
        groups[pair_mask],
    )

    assert np.array_equal(model.classes_, PAIR)

    specialist = model.predict_proba(X_test)

    assert specialist.shape == (421, 2)
    assert np.isfinite(specialist).all()
    assert np.allclose(specialist.sum(axis=1), 1)

    # Exact refinement previously validated on
    # both subject partitions.
    predictions = refine(
        general, specialist, weight=0.5
    )

    gate = np.isin(general_pred, PAIR)

    assert np.array_equal(
        predictions[~gate], general_pred[~gate]
    )

    changed = predictions != general_pred

    assert np.all(gate[changed])

    print("\n=== REFINEMENT AUDIT ===")
    print("Eligible predictions:", int(gate.sum()))
    print("Changed predictions:", int(changed.sum()))
    print("Non-gated predictions changed: 0")

    np.savez_compressed(
        DEST / "test_probabilities.npz",
        sample_ids=test_ids,
        general_classes=LABELS,
        specialist_classes=PAIR,
        general=general,
        specialist= specialist,
        predictions=predictions,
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

    # Verify both reported validation results.
    original = pd.read_csv(
        OUTPUT / "benchmark_v8/model_comparison.csv"
    )

    robust = pd.read_csv(
        OUTPUT / "robustness_v1/model_comparison.csv"
    )

    original_score = float(
        original.loc[
            original.experiment == "shape_svm",
            "mean_macro_f1",
        ].iloc[0]
    )

    robust_score = float(
        robust.loc[
            robust.model == "v8",
            "new_cv",
        ].iloc[0]
    )

    assert abs(original_score - 0.939920) < 1e-5
    assert abs(robust_score - 0.934419) < 1e-5

    path = DEST / "submission.csv"
    submission.to_csv(path, index=False)

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    manifest = {
        "version": "v8",
        "general_model": "v4_equal_weight_ensemble",
        "specialist": "calibrated_shape_svm",
        "specialist_weight": 0.5,
        "general_features": 766,
        "shape_features": 992,
        "specialist_training_recordings": 472,
        "original_cv": original_score,
        "robustness_cv": robust_score,
        "mean_across_partitions": (
            original_score + robust_score
        ) / 2,
        "predictions_changed": int(changed.sum()),
        "non_gated_predictions_changed": 0,
        "fitted_on_test_data": False,
        "submission_sha256": digest,
        "elapsed_seconds": time.perf_counter() - start,
    }

    (DEST / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\n=== SUBMISSION AUDIT ===")
    print("Columns:", list(submission.columns))
    print("Rows:", len(submission))
    print("Duplicate IDs: 0")
    print("Missing IDs: 0")
    print("Unexpected IDs: 0")
    print("Invalid labels: 0")

    print("\n=== FINAL VERIFICATION ===")
    print("Original CV:", original_score)
    print("Robustness CV:", robust_score)
    print("Fitted on test data: No")
    print("SHA256:", digest)
    print("Submission:", path)

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V8 submission ready.")


if __name__ == "__main__":
    main()
