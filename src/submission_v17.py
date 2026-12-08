"""EchoGuard official submission candidate V17."""

import time
import json
import hashlib

import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
from src.features_v8 import extract_features_v8
from src.features_v10 import extract_sequence
from src.benchmark_v10 import build_matrices
from src.benchmark_v18 import motion_views
from src.inference_v17 import fit_v17

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "submission_v17"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])


def main():

    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train/metadata.csv")
    test = pd.read_csv(DATA / "test/metadata.csv")
    template = pd.read_csv(DATA / "sample_submission.csv")

    train_ids = train.sample_id.to_numpy(dtype=str)
    test_ids = test.sample_id.to_numpy(dtype=str)

    n_train = len(train)
    n_test = len(test)

    assert n_train == 1331
    assert n_test == 421

    assert train.sample_id.is_unique
    assert test.sample_id.is_unique
    assert template.sample_id.is_unique

    assert not (
        set(train_ids) & set(test_ids)
    )

    assert set(template.sample_id.astype(str)) == set(test_ids)

    print("=== ECHOGUARD V17 OFFICIAL SUBMISSION ===")
    print("Training recordings:", n_train)
    print("Test recordings:", n_test)

    # Verify the frozen development results.

    ranking = pd.read_csv(
        OUTPUT / "benchmark_v20/model_ranking.csv"
    ).set_index("model")

    assert np.isclose(
        ranking.loc["v17", "fresh_average"],
        0.938695,
        atol=1e-6,
    )

    print("Frozen V17 validation results: VERIFIED")

    def load_train(relative):
        cache = np.load(
            OUTPUT / relative,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], train_ids
        )

        return cache

    baseline = load_train(
        "validation_v1/baseline_train_features.npz"
    )["X"]

    v2 = load_train(
        "features_v2/train_features.npz"
    )

    v3 = load_train(
        "features_v3/train_features.npz"
    )

    shape = load_train(
        "features_v8/train_features.npz"
    )

    temporal = load_train(
        "features_v10/train_sequences.npz"
    )

    X_train = np.column_stack([
        baseline,
        v2["X"],
        v3["X"],
    ])

    S_train = shape["X"]
    Q_train = temporal["X"]

    assert X_train.shape == (1331, 766)
    assert S_train.shape == (1331, 992)
    assert Q_train.shape == (1331, 32, 19)

    # Reuse validated test feature caches.

    cached_v2 = np.load(
        OUTPUT / "submission_v2/test_features.npz",
        allow_pickle=False,
    )

    cached_v3 = np.load(
        OUTPUT / "submission_v4/test_features_v3.npz",
        allow_pickle=False,
    )

    def test_order(cache):

        cached_ids = cache["sample_ids"].astype(str)

        assert len(cached_ids) == n_test
        assert len(set(cached_ids)) == n_test
        assert set(cached_ids) == set(test_ids)

        lookup = {
            sample_id: i
            for i, sample_id in enumerate(cached_ids)
        }

        return np.array([
            lookup[sample_id]
            for sample_id in test_ids
        ])

    order2 = test_order(cached_v2)
    order3 = test_order(cached_v3)

    assert np.array_equal(
        cached_v2["feature_names"],
        v2["feature_names"],
    )

    assert np.array_equal(
        cached_v3["feature_names"],
        v3["feature_names"],
    )

    X_test = np.column_stack([
        cached_v2["X_baseline"][order2],
        cached_v2["X_advanced"][order2],
        cached_v3["X"][order3],
    ])

    assert X_test.shape == (421, 766)

    # Extract recording-local features independently.
    # V17 requires temporal and shape features for ALL
    # test recordings, not only the old V18 gate.

    print("\n=== EXTRACTING TEST FEATURES ===")

    shape_names = shape["feature_names"].tolist()

    shape_rows = []
    sequence_rows = []

    for i, sample_id in enumerate(test_ids, 1):

        path = DATA / "test/radar" / f"{sample_id}.npy"

        features = extract_features_v8(path)

        if isinstance(features, dict):

            assert list(features) == shape_names

            feature_row = [
                features[name]
                for name in shape_names
            ]

        else:
            feature_row = np.asarray(features)

        feature_row = np.asarray(
            feature_row, dtype=np.float32
        )

        assert feature_row.shape == (992,)

        sequence = np.asarray(
            extract_sequence(path),
            dtype=np.float32,
        )

        assert sequence.shape == (32, 19)

        shape_rows.append(feature_row)
        sequence_rows.append(sequence)

        if i % 50 == 0 or i == n_test:

            print(
                f"[{i}/{n_test}] extracted",
                flush=True,
            )

    S_test = np.asarray(
        shape_rows, dtype=np.float32
    )

    Q_test = np.asarray(
        sequence_rows, dtype=np.float32
    )

    assert S_test.shape == (421, 992)
    assert Q_test.shape == (421, 32, 19)

    np.savez_compressed(
        DEST / "test_features.npz",
        sample_ids=test_ids,
        X=X_test,
        S=S_test,
        sequences=Q_test,
        shape_feature_names=np.asarray(shape_names),
    )

    X = np.vstack([X_train, X_test])
    S = np.vstack([S_train, S_test])
    Q = np.concatenate([Q_train, Q_test], axis=0)

    T = Q.reshape(n_train+n_test, -1)

    for matrix in [X, S, Q, T]:
        assert np.isfinite(matrix).all()

    # Test labels are unavailable and never used.
    # Synthetic groups are only bookkeeping markers.

    y = np.concatenate([
        train.label.to_numpy(),
        np.full(n_test, -1, dtype=int),
    ])

    groups = np.empty(
        n_train+n_test, dtype=object
    )

    groups[:n_train] = train.subject_id.to_numpy()
    groups[n_train:] = "__inference_only__"

    tr = np.arange(n_train)

    va = np.arange(
        n_train, n_train+n_test
    )

    assert set(y[tr]) == set(LABELS)
    assert np.all(y[va] == -1)

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    refs = tr[np.isin(y[tr], PAIR)]

    assert len(refs) == 472
    assert np.all(refs < n_train)

    qmap = np.arange(len(y))

    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    assert np.all(rmap[va] == -1)

    print("\n=== BUILDING ELASTIC DISTANCES ===")

    views = motion_views(Q)

    distances = {}

    for name in [
        "original",
        "smooth",
        "derivative",
        "invariant",
    ]:

        print(f"Computing {name} distances...")

        _, d = build_matrices(
            views[name], qmap, refs
        )

        assert d.shape == (1752, 472)
        assert np.isfinite(d).all()

        distances[name] = d

    D = distances["original"]

    multiscale = (
        0.50 * np.maximum(D, 0)
        + 0.30 * np.maximum(distances["smooth"], 0)
        + 0.20 * np.maximum(distances["derivative"], 0)
    )

    D_orientation = (
        0.50 * multiscale
        + 0.50 * np.maximum(distances["invariant"], 0)
    )

    print("\n=== TRAINING FINAL V17 ===", flush=True)

    probabilities = fit_v17(
        X, S, T,
        D, D_orientation,
        tr, va, qmap, rmap,
        y, groups,
    )

    assert probabilities.shape == (421, 6)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.allclose(
        probabilities.sum(axis=1), 1
    )

    # Standard argmax. V25 threshold changes rejected.

    predictions = LABELS[
        np.argmax(probabilities, axis=1)
    ]

    assert len(predictions) == 421
    assert set(predictions).issubset(set(LABELS))

    lookup = pd.Series(
        predictions,
        index=test_ids,
    )

    submission = template[["sample_id"]].copy()

    submission["label"] = (
        submission.sample_id.astype(str)
        .map(lookup)
        .astype(int)
    )

    assert submission.shape == (421, 2)
    assert submission.columns.tolist() == [
        "sample_id", "label"
    ]

    assert not submission.isna().any().any()

    path = DEST / "submission.csv"

    submission.to_csv(path, index=False)

    readback = pd.read_csv(path)

    assert readback.equals(submission)

    assert np.array_equal(
        readback.sample_id.to_numpy(),
        template.sample_id.to_numpy(),
    )

    # Compare predictions with official V18.
    # No test labels are involved.

    previous = pd.read_csv(
        OUTPUT / "submission_v18/submission.csv"
    )

    assert previous.sample_id.is_unique

    previous = previous.set_index(
        "sample_id"
    ).loc[submission.sample_id]

    old = previous.label.to_numpy()
    new = submission.label.to_numpy()

    changed = int(np.sum(old != new))

    print("\n=== V17 SUBMISSION COMPARISON ===")

    print("Changed predictions vs V18:", changed)

    print("\nClass distribution:")

    print(pd.DataFrame({
        "V18": pd.Series(old).value_counts(),
        "V17": pd.Series(new).value_counts(),
    }).reindex(LABELS, fill_value=0)
      .fillna(0).astype(int).to_string())

    print("\nPrediction transitions:")

    print(pd.crosstab(
        old, new,
        rownames=["V18"],
        colnames=["V17"],
    ).to_string())

    np.savez_compressed(
        DEST / "test_probabilities.npz",
        sample_ids=test_ids,
        classes=LABELS,
        probabilities=probabilities,
        predictions=predictions,
    )

    checksum = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    manifest = {
        "model": "V17 tuned kernel hybrid 25%",
        "training_recordings": n_train,
        "test_recordings": n_test,
        "training_subjects": int(
            train.subject_id.nunique()
        ),
        "grouped_development_f1": 0.942701,
        "fresh_grouped_f1": 0.938695,
        "unseen_site_pooled_f1": 0.931016,
        "changed_vs_v18": changed,
        "decision_bias": 0.0,
        "test_fitting": False,
        "sha256": checksum,
    }

    (DEST / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    print("\n=== FINAL SUBMISSION AUDIT ===")
    print("Training recordings: 1331")
    print("Training subjects: 80")
    print("Predictions: 421")
    print("Missing predictions: 0")
    print("Duplicate IDs: 0")
    print("Valid labels: YES")
    print("Official template order: VERIFIED")
    print("Test labels used: No")
    print("Test fitting: No")
    print("Decision threshold modification: No")
    print("SHA-256:", checksum)
    print("Submission:", path)
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V17 submission ready.")


if __name__ == "__main__":
    main()
