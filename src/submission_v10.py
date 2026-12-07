"""EchoGuard V10: elastic temporal specialist submission."""

import hashlib
import json
import time

import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
from src.features_v10 import extract_sequence
from src.benchmark_v10 import (
    build_matrices,
    calibrated_neighbor,
)
from src.benchmark_v7 import refine

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "submission_v10"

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

    y_train = train.label.to_numpy()

    assert train.sample_id.is_unique
    assert test.sample_id.is_unique
    assert sample.sample_id.is_unique
    assert not set(train_ids) & set(test_ids)

    print("=== ECHOGUARD V10 SUBMISSION ===")

    # Verify completed robustness evaluation.
    robustness = pd.read_csv(
        OUTPUT / "robustness_v10/model_comparison.csv"
    )

    expected_scores = {
        "original": 0.943569,
        "alternative": 0.937954,
        "unseen_site": 0.924193,
    }

    validated_scores = {}

    for protocol, expected in expected_scores.items():

        row = robustness.loc[
            (robustness.protocol == protocol)
            & (robustness.model == "v10")
        ]

        assert len(row) == 1

        metric = (
            "pooled_f1"
            if protocol == "unseen_site"
            else "mean_macro_f1"
        )

        score = float(row[metric].iloc[0])

        assert abs(score - expected) < 1e-5

        validated_scores[protocol] = score

        print(f"{protocol}: {score:.6f}")

    print("PASS: All three validation results confirmed.")

    sequence_cache = np.load(
        OUTPUT / "features_v10/train_sequences.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        train_ids, sequence_cache["sample_ids"]
    )

    X_train = sequence_cache["X"]

    assert X_train.shape == (1331, 32, 19)
    assert np.isfinite(X_train).all()

    previous = np.load(
        OUTPUT / "submission_v8/test_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        test_ids, previous["sample_ids"]
    )

    assert np.array_equal(
        previous["general_classes"], LABELS
    )

    assert np.array_equal(
        previous["specialist_classes"], PAIR
    )

    general = previous["general"]
    old = previous["specialist"]

    assert general.shape == (421, 6)
    assert old.shape == (421, 2)

    assert np.isfinite(general).all()
    assert np.isfinite(old).all()

    assert np.allclose(general.sum(axis=1), 1)
    assert np.allclose(old.sum(axis=1), 1)

    v8_pred = refine(
        general, old, weight=0.5
    )

    assert np.array_equal(
        v8_pred, previous["predictions"]
    )

    v8_csv = pd.read_csv(
        OUTPUT / "submission_v8/submission.csv"
    )

    assert v8_csv.sample_id.is_unique

    assert np.array_equal(
        v8_pred,
        v8_csv.set_index("sample_id")
        .loc[test.sample_id, "label"]
        .to_numpy(),
    )

    print("PASS: V8 reference reproduced.")

    gate = np.isin(
        LABELS[np.argmax(general, axis=1)],
        PAIR,
    )

    eligible = np.flatnonzero(gate)

    assert len(eligible) > 0

    print("\n=== TEST SEQUENCE EXTRACTION ===")
    print("Eligible recordings:", len(eligible))

    test_sequences = []

    for i, idx in enumerate(eligible, 1):

        sample_id = test.sample_id.iloc[idx]

        test_sequences.append(
            extract_sequence(
                DATA / "test/radar"
                / f"{sample_id}.npy"
            )
        )

        if i % 50 == 0 or i == len(eligible):
            print(
                f"[{i}/{len(eligible)}] processed",
                flush=True,
            )

    X_test = np.stack(test_sequences)

    assert X_test.shape == (
        len(eligible), 32, 19
    )

    assert np.isfinite(X_test).all()

    np.savez_compressed(
        DEST / "test_sequences.npz",
        X=X_test,
        sample_ids=test_ids[eligible],
    )

    # Test recordings are inference queries only.
    # Reference recordings come exclusively from training.

    X = np.concatenate([
        X_train, X_test
    ], axis=0)

    refs = np.flatnonzero(
        np.isin(y_train, PAIR)
    )

    assert len(refs) == 472

    inference = (
        len(train) + np.arange(len(eligible))
    )

    query = np.concatenate([
        refs, inference
    ])

    qmap = np.full(len(X), -1, dtype=int)
    rmap = np.full(len(X), -1, dtype=int)

    qmap[query] = np.arange(len(query))
    rmap[refs] = np.arange(len(refs))

    # Unlabelled placeholders are never used for fitting.

    y = np.concatenate([
        y_train,
        np.full(len(eligible), -1, dtype=int),
    ])

    groups = np.concatenate([
        np.array([
            f"train:{s}" for s in train.subject_id
        ]),
        np.full(len(eligible), "inference-only"),
    ])

    assert np.all(refs < len(train))
    assert np.all(inference >= len(train))

    assert not (
        set(groups[refs]) & set(groups[inference])
    )

    print("\n=== ELASTIC DISTANCE COMPUTATION ===")

    _, D_dtw = build_matrices(
        X, query, refs
    )

    assert np.isfinite(D_dtw).all()

    print("\n=== GROUPED SPECIALIST CALIBRATION ===")

    p_dtw = calibrated_neighbor(
        D_dtw,
        refs,
        inference,
        qmap,
        rmap,
        y,
        groups,
    )

    assert p_dtw.shape == (len(eligible), 2)
    assert np.isfinite(p_dtw).all()
    assert np.allclose(p_dtw.sum(axis=1), 1)

    # Frozen V10 configuration.
    # 50% V8 specialist + 50% DTW specialist.

    hybrid = old.copy()

    hybrid[eligible] = (
        old[eligible] + p_dtw
    ) / 2

    # Preserve the original general/specialist weighting.

    predictions = refine(
        general, hybrid, weight=0.5
    )

    assert np.array_equal(
        predictions[~gate], v8_pred[~gate]
    )

    changed = predictions != v8_pred

    assert np.all(gate[changed])

    print("\n=== REFINEMENT AUDIT ===")
    print("Eligible predictions:", int(gate.sum()))
    print("Changes relative to V8:", int(changed.sum()))
    print("Non-gated predictions changed: 0")

    np.savez_compressed(
        DEST / "test_probabilities.npz",
        sample_ids=test_ids,
        general_classes=LABELS,
        specialist_classes=PAIR,
        general=general,
        hybrid_specialist=hybrid,
        dtw_probabilities=p_dtw,
        eligible_ids=test_ids[eligible],
        predictions=predictions,
    )

    result = pd.DataFrame({
        "sample_id": test.sample_id,
        "label": predictions.astype(int),
    })

    assert result.sample_id.is_unique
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

    assert set(
        submission.label
    ).issubset(set(LABELS))

    assert np.array_equal(
        submission.sample_id.to_numpy(),
        sample.sample_id.to_numpy(),
    )

    path = DEST / "submission.csv"
    submission.to_csv(path, index=False)

    # Read back the actual submission file.

    audit = pd.read_csv(path)

    pd.testing.assert_frame_equal(
        submission, audit
    )

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    manifest = {
        "version": "v10",
        "model": "V8 plus DTW hybrid specialist",
        "reference_recordings": len(refs),
        "sequence_steps": 32,
        "sequence_channels": 19,
        "original_cv": validated_scores["original"],
        "alternative_cv": validated_scores["alternative"],
        "unseen_site_pooled_f1":
            validated_scores["unseen_site"],
        "specialist_weight": 0.5,
        "dtw_weight_within_specialist": 0.5,
        "predictions_changed_from_v8": int(changed.sum()),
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

    for protocol, score in validated_scores.items():
        print(f"{protocol}: {score:.6f}")

    print("Fitted on test data: No")
    print("SHA256:", digest)
    print("Submission:", path)

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V10 submission ready.")


if __name__ == "__main__":
    main()
