"""EchoGuard V30 independent equal-weight submission.

Candidate frozen following V31 validation.
All learned transformations fitted on training data only.
"""

import time
import json
import hashlib

import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
from src.features_v8 import extract_features_v8
from src.features_v10 import extract_sequence
from src.features_v26 import extract_v26
from src.features_v27 import extract_v27
from src.features_v28 import extract_v28
from src.features_v29 import extract_v29

from src.models_v30 import (
    LABELS, PAIR, check,
    load_banks, fit_v30,
)

from src.benchmark_v13 import soft_hierarchy

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "submission_v30_equal"

CANDIDATE = "independent_equal"


def load_cache(path):

    return np.load(
        OUTPUT / path,
        allow_pickle=False,
    )


def align_cache(cache, ids, key):

    cached_ids = cache["sample_ids"].astype(str)

    assert len(np.unique(cached_ids)) == len(cached_ids)
    assert set(cached_ids) == set(ids)

    positions = {
        sample_id: i
        for i, sample_id in enumerate(cached_ids)
    }

    index = np.asarray([
        positions[sample_id]
        for sample_id in ids
    ])

    matrix = cache[key][index]

    assert len(matrix) == len(ids)
    assert np.isfinite(matrix).all()

    return matrix


def ordered_vector(features, names):

    assert isinstance(features, dict)

    assert list(features) == list(names)

    values = np.asarray(
        list(features.values()),
        dtype=np.float32,
    )

    assert np.isfinite(values).all()

    return values


def shape_vector(features, names):

    if isinstance(features, dict):

        return ordered_vector(
            features, names
        )

    if isinstance(features, tuple):

        assert len(features) == 2

        values, actual_names = features

        assert list(actual_names) == list(names)

        values = np.asarray(
            values, dtype=np.float32
        )

    else:

        values = np.asarray(
            features, dtype=np.float32
        )

    assert values.shape == (992,)
    assert np.isfinite(values).all()

    return values


def compose(general, specialist):

    return check(
        soft_hierarchy(
            general["equal"],
            specialist["equal"],
        ),
        len(general["equal"]),
        6,
    )


def verify_historical(banks, meta, ids):

    print("\n=== V31 REGRESSION TEST ===")

    ranking = pd.read_csv(
        OUTPUT / "benchmark_v31/model_ranking.csv"
    ).set_index("model")

    score = ranking.loc[
        CANDIDATE, "fresh_average"
    ]

    assert np.isclose(
        score, .940571,
        atol=1e-6, rtol=0,
    )

    historical = pd.read_csv(
        OUTPUT / "benchmark_v31/oof_fresh_a.csv",
        dtype={"sample_id": str},
    )

    assert historical.sample_id.is_unique
    assert set(historical.sample_id) == set(ids)

    historical = historical.set_index(
        "sample_id"
    ).loc[ids]

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            historical[col].to_numpy(),
            meta[col].to_numpy(),
        )

    cache = load_cache(
        "benchmark_v31/probabilities_fresh_a.npz"
    )

    assert np.array_equal(
        cache["sample_ids"], ids
    )

    assert np.array_equal(
        cache["classes"], LABELS
    )

    folds = historical.fold.to_numpy()

    tr = np.flatnonzero(folds != 1)
    va = np.flatnonzero(folds == 1)

    general, specialist = fit_v30(
        banks,
        tr,
        va,
        meta.label.to_numpy(),
        meta.subject_id.to_numpy(),
    )

    rebuilt = compose(
        general, specialist
    )

    expected = cache[CANDIDATE][va]

    difference = np.max(
        np.abs(rebuilt-expected)
    )

    print(
        "Maximum probability difference:",
        difference,
    )

    assert np.allclose(
        rebuilt, expected,
        atol=1e-7, rtol=1e-6,
    )

    predictions = LABELS[
        rebuilt.argmax(axis=1)
    ]

    assert np.array_equal(
        predictions,
        historical[CANDIDATE].to_numpy()[va],
    )

    print("PASS: V31 historical reconstruction")

    return float(score)


def extract_test_banks(ids):

    v2 = load_cache(
        "submission_v2/test_features.npz"
    )

    v3 = load_cache(
        "submission_v4/test_features_v3.npz"
    )

    train_v2 = load_cache(
        "features_v2/train_features.npz"
    )

    train_v3 = load_cache(
        "features_v3/train_features.npz"
    )

    assert np.array_equal(
        v2["feature_names"],
        train_v2["feature_names"],
    )

    assert np.array_equal(
        v3["feature_names"],
        train_v3["feature_names"],
    )

    baseline = align_cache(
        v2, ids, "X_baseline"
    )

    advanced = align_cache(
        v2, ids, "X_advanced"
    )

    V3 = align_cache(
        v3, ids, "X"
    )

    assert baseline.shape == (421, 16)
    assert advanced.shape == (421, 470)
    assert V3.shape == (421, 280)

    X = np.column_stack([
        baseline, advanced, V3
    ])

    shape_names = load_cache(
        "features_v8/train_features.npz"
    )["feature_names"]

    c26 = load_cache(
        "features_v26/train_features.npz"
    )

    c27 = load_cache(
        "features_v27/train_features.npz"
    )

    c28 = load_cache(
        "features_v28/train_features.npz"
    )

    c29 = load_cache(
        "features_v29/train_features.npz"
    )

    rows = {
        key: []
        for key in [
            "shape",
            "temporal",
            "gabor",
            "adaptive",
            "wavelet",
            "modulation",
            "amplitude",
            "phase",
        ]
    }

    print("\n=== TEST FEATURE EXTRACTION ===")

    for i, sample_id in enumerate(ids, 1):

        path = (
            DATA / "test/radar"
            / f"{sample_id}.npy"
        )

        assert path.is_file()

        shape = shape_vector(
            extract_features_v8(path),
            shape_names,
        )

        assert shape.shape == (992,)

        sequence = np.asarray(
            extract_sequence(path),
            dtype=np.float32,
        )

        assert sequence.shape == (32, 19)

        gabor, _ = extract_v26(path)

        clutter = extract_v27(path)

        wavelet, modulation = extract_v28(path)

        amplitude, phase = extract_v29(path)

        rows["shape"].append(shape)

        rows["temporal"].append(
            sequence.ravel()
        )

        rows["gabor"].append(
            ordered_vector(
                gabor,
                c26["gabor_names"],
            )
        )

        rows["adaptive"].append(
            ordered_vector(
                clutter["adaptive"],
                c27["feature_names"],
            )
        )

        rows["wavelet"].append(
            ordered_vector(
                wavelet,
                c28["wavelet_names"],
            )
        )

        rows["modulation"].append(
            ordered_vector(
                modulation,
                c28["modulation_names"],
            )
        )

        rows["amplitude"].append(
            ordered_vector(
                amplitude,
                c29["amplitude_names"],
            )
        )

        rows["phase"].append(
            ordered_vector(
                phase,
                c29["phase_names"],
            )
        )

        if i % 25 == 0 or i == len(ids):

            print(
                f"[{i}/{len(ids)}] extracted",
                flush=True,
            )

    rows = {
        key: np.asarray(
            values, dtype=np.float32
        )
        for key, values in rows.items()
    }

    banks = {
        "spectral": X,
        "compact": V3,
        "shape": rows["shape"],
        "temporal": rows["temporal"],
        "gabor": rows["gabor"],
        "adaptive": rows["adaptive"],
        "wavelet": np.column_stack([
            rows["wavelet"],
            rows["modulation"],
        ]),
        "phase": np.column_stack([
            rows["amplitude"],
            rows["phase"],
        ]),
        "physics": np.column_stack([
            V3,
            rows["gabor"],
            rows["wavelet"],
            rows["amplitude"],
            rows["phase"],
        ]),
    }

    return banks


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    train = pd.read_csv(
        DATA / "train/metadata.csv",
        dtype={"sample_id": str},
    )

    train_ids = train.sample_id.to_numpy(
        dtype=str
    )

    assert len(train) == 1331
    assert train.sample_id.is_unique
    assert set(train.label) == set(LABELS)
    assert train.subject_id.nunique() == 80

    train_banks = load_banks(
        OUTPUT, train_ids
    )

    validation_score = verify_historical(
        train_banks, train, train_ids
    )

    # Test access begins only after the
    # frozen candidate passes reconstruction.

    test = pd.read_csv(
        DATA / "test/metadata.csv",
        dtype={"sample_id": str},
    )

    template = pd.read_csv(
        DATA / "sample_submission.csv",
        dtype={"sample_id": str},
    )

    test_ids = test.sample_id.to_numpy(
        dtype=str
    )

    assert len(test) == len(template) == 421

    assert test.sample_id.is_unique
    assert template.sample_id.is_unique

    assert "label" not in test.columns

    assert list(template.columns) == [
        "sample_id", "label"
    ]

    assert set(template.sample_id) == set(test_ids)

    assert not (
        set(train_ids) & set(test_ids)
    )

    test_banks = extract_test_banks(test_ids)

    assert set(test_banks) == set(train_banks)

    banks = {}

    print("\n=== FEATURE BANK AUDIT ===")

    for name, training in train_banks.items():

        testing = test_banks[name].astype(
            training.dtype
        )

        assert testing.shape == (
            421, training.shape[1]
        )

        assert np.isfinite(testing).all()

        banks[name] = np.vstack([
            training,
            testing,
        ])

        assert np.array_equal(
            banks[name][:1331], training
        )

        print(
            name,
            "train:", training.shape,
            "test:", testing.shape,
        )

    np.savez_compressed(
        DEST / "test_features.npz",
        sample_ids=test_ids,
        **test_banks,
    )

    # Unlabeled test rows cannot enter training.

    y = np.concatenate([
        train.label.to_numpy(),
        np.full(421, -1, dtype=int),
    ])

    groups = np.empty(
        1752, dtype=object
    )

    groups[:1331] = (
        train.subject_id.to_numpy()
    )

    groups[1331:] = "__inference_only__"

    tr = np.arange(1331)
    va = np.arange(1331, 1752)

    assert np.all(y[va] == -1)
    assert set(y[tr]) == set(LABELS)

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    print("\n=== FULL TRAINING ===")

    general, specialist = fit_v30(
        banks, tr, va, y, groups
    )

    probabilities = compose(
        general, specialist
    )

    predictions = LABELS[
        probabilities.argmax(axis=1)
    ]

    assert predictions.shape == (421,)
    assert np.isin(predictions, LABELS).all()

    mapping = pd.Series(
        predictions,
        index=test_ids,
    )

    result = template.copy()

    result["label"] = (
        result.sample_id.map(mapping)
    )

    assert result.label.notna().all()

    result["label"] = result.label.astype(int)

    assert set(result.label) == set(LABELS)

    # Compare with V18 only for duplicate detection,
    # not for selecting individual predictions.

    previous = pd.read_csv(
        OUTPUT / "submission_v18/submission.csv",
        dtype={"sample_id": str},
    )

    assert previous.sample_id.is_unique

    assert set(previous.sample_id) == set(
        result.sample_id
    )

    previous = previous.set_index(
        "sample_id"
    ).loc[result.sample_id]

    changed = int(np.sum(
        previous.label.to_numpy()
        != result.label.to_numpy()
    ))

    print("\n=== PREDICTION TRANSITIONS ===")

    print(pd.crosstab(
        previous.label.to_numpy(),
        result.label.to_numpy(),
        rownames=["V18"],
        colnames=["V30 equal"],
    ))

    assert changed > 0, (
        "Identical to V18: do not submit"
    )

    # Also prevent duplicating today's V17 submission.

    v17 = pd.read_csv(
        OUTPUT / "submission_v17/submission.csv",
        dtype={"sample_id": str},
    )

    assert v17.sample_id.is_unique
    assert set(v17.sample_id) == set(test_ids)

    v17 = v17.set_index(
        "sample_id"
    ).loc[result.sample_id]

    changed_v17 = int(np.sum(
        v17.label.to_numpy()
        != result.label.to_numpy()
    ))

    assert changed_v17 > 0, (
        "Identical to V17: do not submit"
    )

    destination = DEST / "submission.csv"

    result.to_csv(
        destination, index=False
    )

    reread = pd.read_csv(
        destination,
        dtype={"sample_id": str},
    )

    assert reread.equals(result)

    digest = hashlib.sha256(
        destination.read_bytes()
    ).hexdigest()

    np.savez_compressed(
        DEST / "test_probabilities.npz",
        sample_ids=test_ids,
        classes=LABELS,
        probabilities=probabilities,
        general=general["equal"],
        specialist=specialist["equal"],
    )

    manifest = {
        "model": "V30 independent equal",
        "validation": "V31",
        "fresh_average": validation_score,
        "grouped_average": .940813,
        "unseen_site_pooled": .931657,
        "train_rows": 1331,
        "test_rows": 421,
        "changed_vs_v18": changed,
        "changed_vs_v17": changed_v17,
        "test_fitting": False,
        "external_data": False,
        "pretrained_models": False,
        "deep_learning": False,
        "sha256": digest,
    }

    (DEST / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
        ) + "\n"
    )

    print("\n=== FINAL SUBMISSION AUDIT ===")

    print("Candidate: V30 independent equal")
    print("V31 reconstruction: PASS")
    print("Training recordings:", len(tr))
    print("Inference recordings:", len(va))
    print("Changed vs V18:", changed)
    print("Changed vs V17:", changed_v17)

    print("\nPredicted class counts:")
    print(result.label.value_counts().sort_index())

    print("\nTemplate alignment: PASS")
    print("Training/inference overlap: 0")
    print("Test fitting: No")
    print("External data: No")
    print("Deep learning: No")
    print("SHA256:", digest)
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V30 equal submission ready.")
    print("File:", destination)


if __name__ == "__main__":
    main()
