"""EchoGuard V39: frozen five-expert inference pipeline."""

import hashlib
import json
import time

import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
from src.features_v8 import extract_features_v8
from src.features_v10 import extract_sequence
from src.features_v26 import extract_v26
from src.features_v27 import extract_v27
from src.features_v28 import extract_v28
from src.features_v29 import extract_v29

from src.dataset_audit_v32 import signal_analysis
from src.feature_audit_v33 import load_features

from src.benchmark_v37 import fit_candidate
from src.models_v39 import LABELS, fit_elastic
from src.benchmark_v18 import motion_views
from src.benchmark_v10 import build_matrices

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "submission_v39"

DISTANCE_NAMES = [
    "original",
    "multiscale",
    "orientation",
]


def check(p, n):

    assert p.shape == (n, 6)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def load_cache(path, ids):

    cache = np.load(
        OUTPUT / path,
        allow_pickle=False,
    )

    assert np.array_equal(
        cache["sample_ids"].astype(str),
        ids,
    ), f"Sample alignment failed: {path}"

    return cache


def ordered_cache(path, ids):

    cache = np.load(
        OUTPUT / path,
        allow_pickle=False,
    )

    cached_ids = cache["sample_ids"].astype(str)

    assert len(np.unique(cached_ids)) == len(ids)
    assert set(cached_ids) == set(ids)

    lookup = {
        sid: i
        for i, sid in enumerate(cached_ids)
    }

    order = np.asarray([
        lookup[sid] for sid in ids
    ])

    return cache, order


def vector(values, names):

    """Preserve the training feature order."""

    if isinstance(values, dict):

        assert set(values) == set(names)

        result = np.asarray([
            values[name] for name in names
        ], dtype=np.float32)

    elif isinstance(values, tuple):

        candidates = []

        for part in values:

            try:

                result = vector(part, names)
                candidates.append(result)

            except (
                AssertionError,
                ValueError,
                TypeError,
            ):

                continue

        assert len(candidates) == 1

        result = candidates[0]

    else:

        result = np.asarray(
            values,
            dtype=np.float32,
        ).ravel()

    assert result.shape == (len(names),)
    assert np.isfinite(result).all()

    return result


def reconstruct(
    X, names, y, groups, sites,
    ids, distances,
):

    print("=== HISTORICAL REGRESSION TEST ===")

    historical = pd.read_csv(
        OUTPUT / "benchmark_v40/oof_fresh_a.csv",
        dtype={"sample_id": str},
    )

    assert historical.sample_id.is_unique
    assert set(historical.sample_id) == set(ids)

    historical = historical.set_index(
        "sample_id"
    ).loc[ids]

    assert np.array_equal(
        historical.label.to_numpy(), y
    )

    assert np.array_equal(
        historical.subject_id.to_numpy(), groups
    )

    assert np.array_equal(
        historical.site.to_numpy(), sites
    )

    fold = historical.fold.min()

    tr = np.flatnonzero(
        historical.fold.to_numpy() != fold
    )

    va = np.flatnonzero(
        historical.fold.to_numpy() == fold
    )

    p36, _, indices = fit_candidate(
        X, y, groups, sites,
        names, tr, va,
    )

    elastic = fit_elastic(
        distances, tr, va, y, groups
    )

    p = check(
        .8*p36 + .2*elastic,
        len(va),
    )

    expected = load_cache(
        "benchmark_v40/probabilities_fresh_a.npz",
        ids,
    )

    assert np.array_equal(
        expected["classes"], LABELS
    )

    expected = expected["v39_finalist"][va]

    difference = np.max(
        np.abs(p-expected)
    )

    print(
        "Maximum probability difference:",
        difference,
    )

    assert np.allclose(
        p, expected,
        atol=1e-6,
        rtol=1e-5,
    )

    assert np.array_equal(
        p.argmax(axis=1),
        expected.argmax(axis=1),
    )

    print("PASS: V40 historical reconstruction")


def extract_test_features(
    test_ids, names, families,
):

    family_names = {
        family: [
            name.split("::", 2)[2]
            for name in names[families == family]
        ]
        for family in np.unique(families)
    }

    v2, order2 = ordered_cache(
        "submission_v2/test_features.npz",
        test_ids,
    )

    v3, order3 = ordered_cache(
        "submission_v4/test_features_v3.npz",
        test_ids,
    )

    if "feature_names" in v2.files:

        assert np.array_equal(
            v2["feature_names"].astype(str),
            family_names["spectral"],
        )

    if "feature_names" in v3.files:

        assert np.array_equal(
            v3["feature_names"].astype(str),
            family_names["temporal_spectral"],
        )

    cached = {
        "baseline": v2["X_baseline"][order2],
        "spectral": v2["X_advanced"][order2],
        "temporal_spectral": v3["X"][order3],
    }

    for family, values in cached.items():

        assert values.shape == (
            len(test_ids),
            len(family_names[family]),
        )

        assert np.isfinite(values).all()

    bank_order = list(
        dict.fromkeys(families.tolist())
    )

    rows = []
    sequences = []

    print("\n=== TEST FEATURE EXTRACTION ===")

    for i, sid in enumerate(test_ids):

        path = DATA / "test/radar" / f"{sid}.npy"

        assert path.is_file()

        shape = extract_features_v8(path)

        sequence = np.asarray(
            extract_sequence(path),
            dtype=np.float32,
        )

        assert sequence.shape == (32, 19)
        assert np.isfinite(sequence).all()

        gabor, cadence = extract_v26(path)

        clutter = extract_v27(path)

        wavelet, modulation = extract_v28(path)

        amplitude, phase = extract_v29(path)

        physical, _ = signal_analysis(path)

        banks = {
            "baseline": cached["baseline"][i],
            "spectral": cached["spectral"][i],
            "temporal_spectral":
                cached["temporal_spectral"][i],
            "morphology": shape,
            "temporal_sequence": sequence.ravel(),
            "gabor": gabor,
            "cadence": cadence,
            "clutter_standard": clutter["standard"],
            "clutter_low": clutter["low"],
            "clutter_adaptive": clutter["adaptive"],
            "wavelet": wavelet,
            "wavelet_modulation": modulation,
            "amplitude": amplitude,
            "coherent_phase": phase,
            "physical_audit": physical,
        }

        assert set(banks) == set(bank_order)

        row = np.concatenate([
            vector(
                banks[family],
                family_names[family],
            )
            for family in bank_order
        ])

        assert row.shape == (9659,)

        rows.append(row)
        sequences.append(sequence)

        if (i+1) % 25 == 0 or i+1 == len(test_ids):

            print(
                f"[{i+1}/{len(test_ids)}] extracted",
                flush=True,
            )

    X = np.stack(rows)
    Q = np.stack(sequences)

    assert X.shape == (421, 9659)
    assert Q.shape == (421, 32, 19)
    assert np.isfinite(X).all()
    assert np.isfinite(Q).all()

    return X, Q


def inference_distances(
    Qtrain, Qtest, train_distances,
):

    Q = np.concatenate([
        Qtrain, Qtest
    ])

    ntrain = len(Qtrain)
    ntest = len(Qtest)
    n = len(Q)

    tr = np.arange(ntrain)
    va = np.arange(ntrain, n)

    views = motion_views(Q)

    cross = {}

    print("\n=== TEST-TO-TRAIN DTW DISTANCES ===")

    for name in [
        "original",
        "smooth",
        "derivative",
        "invariant",
    ]:

        print(f"Building: {name}", flush=True)

        _, D = build_matrices(
            views[name],
            va,
            tr,
        )

        D = np.asarray(
            np.maximum(D, 0),
            dtype=np.float32,
        )

        assert D.shape == (ntest, ntrain)
        assert np.isfinite(D).all()

        cross[name] = D

    cross["multiscale"] = (
        .5*cross["original"]
        + .3*cross["smooth"]
        + .2*cross["derivative"]
    )

    cross["orientation"] = (
        .5*cross["multiscale"]
        + .5*cross["invariant"]
    )

    distances = {}

    for name in DISTANCE_NAMES:

        D = np.zeros(
            (n, n),
            dtype=np.float32,
        )

        D[:ntrain, :ntrain] = (
            train_distances[name]
        )

        D[ntrain:, :ntrain] = cross[name]

        D[:ntrain, ntrain:] = cross[name].T

        # Test-to-test distances are neither
        # computed nor used by the classifier.

        distances[name] = D

    return distances


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    train = pd.read_csv(
        DATA / "train/metadata.csv",
        dtype={"sample_id": str},
    )

    train_ids = train.sample_id.to_numpy(dtype=str)

    y = train.label.to_numpy()
    groups = train.subject_id.to_numpy(dtype=str)
    sites = train.site.to_numpy(dtype=str)

    assert len(train) == 1331
    assert train.sample_id.is_unique
    assert len(np.unique(groups)) == 80
    assert set(y) == set(LABELS)

    Xtrain, names, families = load_features(train)

    assert Xtrain.shape == (1331, 9659)

    cache = load_cache(
        "benchmark_v39/train_distances.npz",
        train_ids,
    )

    train_distances = {
        name: cache[name]
        for name in DISTANCE_NAMES
    }

    for D in train_distances.values():

        assert D.shape == (1331, 1331)
        assert np.isfinite(D).all()
        assert np.all(D >= 0)

    reconstruct(
        Xtrain, names, y, groups, sites,
        train_ids, train_distances,
    )

    # Test access starts only after successful
    # reconstruction of the frozen candidate.

    test = pd.read_csv(
        DATA / "test/metadata.csv",
        dtype={"sample_id": str},
    )

    template = pd.read_csv(
        DATA / "sample_submission.csv",
        dtype={"sample_id": str},
    )

    test_ids = test.sample_id.to_numpy(dtype=str)

    assert len(test) == 421
    assert test.sample_id.is_unique
    assert template.sample_id.is_unique

    assert set(template.sample_id) == set(test_ids)
    assert not set(train_ids) & set(test_ids)

    assert list(template.columns) == [
        "sample_id", "label"
    ]

    Xtest, Qtest = extract_test_features(
        test_ids, names, families
    )

    Qtrain = load_cache(
        "features_v10/train_sequences.npz",
        train_ids,
    )["X"]

    assert Qtrain.shape == (1331, 32, 19)

    np.savez_compressed(
        DEST / "test_features.npz",
        sample_ids=test_ids,
        X=Xtest,
        Q=Qtest,
        feature_names=names,
    )

    distances = inference_distances(
        Qtrain,
        Qtest,
        train_distances,
    )

    X = np.concatenate([
        Xtrain, Xtest
    ])

    ntrain = len(train)
    ntest = len(test)

    tr = np.arange(ntrain)

    va = np.arange(
        ntrain, ntrain+ntest
    )

    # Test placeholders are never used as
    # training labels, subjects or site features.

    combined_y = np.concatenate([
        y,
        np.full(ntest, -1, dtype=int),
    ])

    combined_groups = np.concatenate([
        groups,
        np.full(ntest, "__inference_only__"),
    ])

    combined_sites = np.concatenate([
        sites,
        np.full(ntest, "__inference_only__"),
    ])

    assert set(combined_y[tr]) == set(LABELS)
    assert np.all(combined_y[va] == -1)

    print("\n=== FULL TRAINING ===")

    print("Fitting four physical-feature experts...")

    p36, experts, indices = fit_candidate(
        X,
        combined_y,
        combined_groups,
        combined_sites,
        names,
        tr,
        va,
    )

    print("Fitting multiclass elastic expert...")

    elastic = fit_elastic(
        distances,
        tr,
        va,
        combined_y,
        combined_groups,
    )

    experts["elastic"] = elastic

    probability = check(
        .8*p36 + .2*elastic,
        ntest,
    )

    assert np.allclose(
        probability,
        np.mean(
            list(experts.values()),
            axis=0,
        ),
    )

    predicted = LABELS[
        probability.argmax(axis=1)
    ]

    assert np.isin(
        predicted, LABELS
    ).all()

    mapping = pd.Series(
        predicted,
        index=test_ids,
    )

    result = template.copy()

    result["label"] = (
        result.sample_id.map(mapping).astype(int)
    )

    assert len(result) == 421
    assert result.sample_id.is_unique
    assert not result.isna().any().any()

    assert np.array_equal(
        result.sample_id,
        template.sample_id,
    )

    assert np.isin(
        result.label, LABELS
    ).all()

    print("\n=== DUPLICATE SUBMISSION CHECK ===")

    comparisons = {}

    for version in [
        "v17",
        "v18",
        "v30_equal",
    ]:

        path = (
            OUTPUT / f"submission_{version}"
            / "submission.csv"
        )

        if not path.exists():

            print(
                f"{version}: local CSV unavailable"
            )

            continue

        previous = pd.read_csv(
            path,
            dtype={"sample_id": str},
        )

        assert previous.sample_id.is_unique
        assert set(previous.sample_id) == set(test_ids)

        previous = previous.set_index(
            "sample_id"
        ).loc[result.sample_id]

        changed = int(np.sum(
            previous.label.to_numpy()
            != result.label.to_numpy()
        ))

        comparisons[version] = changed

        print(
            f"Changed vs {version}: {changed}"
        )

        assert changed > 0, (
            f"Duplicate prediction vector: {version}"
        )

    destination = DEST / "submission.csv"

    result.to_csv(
        destination,
        index=False,
    )

    digest = hashlib.sha256(
        destination.read_bytes()
    ).hexdigest()

    np.savez_compressed(
        DEST / "test_probabilities.npz",
        sample_ids=test_ids,
        classes=LABELS,
        probabilities=probability,
        **experts,
    )

    pd.DataFrame({
        "index": indices,
        "feature": names[indices],
        "family": families[indices],
    }).to_csv(
        DEST / "selected_features.csv",
        index=False,
    )

    manifest = {
        "candidate": "V39 five-expert ensemble",
        "validation": "V40 accepted",
        "representation": "no_duration512",
        "training_recordings": ntrain,
        "training_subjects": int(
            len(np.unique(groups))
        ),
        "inference_recordings": ntest,
        "selected_features": int(len(indices)),
        "weights": {
            name: .2 for name in experts
        },
        "changed_predictions": comparisons,
        "test_fitting": False,
        "external_data": False,
        "deep_learning": False,
        "label_postprocessing": False,
        "sha256": digest,
    }

    (DEST / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\n=== FINAL SUBMISSION AUDIT ===")

    print("Candidate:", manifest["candidate"])
    print("V40 historical reconstruction: PASS")
    print("Training recordings:", ntrain)
    print("Inference recordings:", ntest)
    print("Selected features:", len(indices))

    print("\nPredicted class counts:")
    print(result.label.value_counts().sort_index())

    print("\nTemplate alignment: PASS")
    print("Training/inference overlap: 0")
    print("Test-to-test distance computation: No")
    print("Test fitting: No")
    print("External data: No")
    print("Deep learning: No")
    print("Downstream label correction: No")
    print("SHA256:", digest)

    print(
        "Elapsed seconds:",
        time.perf_counter()-start,
    )

    print("PASS: V39 submission ready.")
    print("File:", destination)


if __name__ == "__main__":
    main()
