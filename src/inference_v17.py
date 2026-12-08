"""EchoGuard V17: frozen tuned-kernel finalist."""

import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
from src.benchmark_v8 import shape_svm
from src.benchmark_v13 import (
    multiclass_svm,
    full_stack,
    soft_hierarchy,
)
from src.benchmark_v17 import nested_search
from src.benchmark_v20 import fit_general
from src.benchmark_v25 import check

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])


def fit_core(
    X, S, T, D,
    tr, va, qmap, rmap, y, groups,
):

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    pair_tr = tr[np.isin(y[tr], PAIR)]

    assert set(y[tr]) == set(LABELS)
    assert set(y[pair_tr]) == {4, 5}

    # V3 spectral features are the final
    # 280 columns of the general matrix.
    assert X.shape[1] == 766
    V = X[:, -280:]

    print("Training general ensemble...", flush=True)

    general = fit_general(X, y, tr, va)

    shape = shape_svm(
        S[pair_tr],
        y[pair_tr],
        groups[pair_tr],
    )

    assert np.array_equal(shape.classes_, PAIR)

    p_shape = check(
        shape.predict_proba(S[va]),
        len(va), 2,
    )

    print("Training nested stack...", flush=True)

    stack = full_stack(
        S, D, pair_tr, va,
        qmap, rmap, y, groups,
        p_shape,
    )

    shape_general = multiclass_svm(
        S[tr], y[tr], groups[tr],
        scale=True,
    )

    temporal_general = multiclass_svm(
        T[tr], y[tr], groups[tr],
        scale=False,
    )

    assert np.array_equal(
        shape_general.classes_, LABELS
    )

    assert np.array_equal(
        temporal_general.classes_, LABELS
    )

    fused = check(
        0.8 * general
        + 0.1 * shape_general.predict_proba(S[va])
        + 0.1 * temporal_general.predict_proba(T[va]),
        len(va), 6,
    )

    print("Selecting V17 kernels...", flush=True)

    tuned, parameters = nested_search(
        S, T, V, D,
        pair_tr, va, rmap, y, groups,
    )

    print("Selected parameters:", parameters)

    specialist = check(
        0.75 * stack
        + 0.125 * tuned["morphology"]
        + 0.125 * tuned["elastic"],
        len(va), 2,
    )

    return check(
        soft_hierarchy(fused, specialist),
        len(va), 6,
    )


def fit_v17(
    X, S, T, D, D_orientation,
    tr, va, qmap, rmap, y, groups,
):
    """Verify historical reconstruction, then fit all train."""

    output = ROOT / "outputs"

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    ids = meta.sample_id.to_numpy(dtype=str)

    assert len(tr) == len(meta) == 1331

    historical = np.load(
        output / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    v13 = np.load(
        output / "benchmark_v13/probabilities_original.npz",
        allow_pickle=False,
    )

    v17 = np.load(
        output / "benchmark_v17/probabilities_original.npz",
        allow_pickle=False,
    )

    for cache in [historical, v13, v17]:
        assert np.array_equal(
            cache["sample_ids"], ids
        )

    assert np.array_equal(
        historical["labels"], y[tr]
    )

    folds = historical["folds"]

    old_tr = tr[folds != 1]
    old_va = tr[folds == 1]

    print("\n=== V17 REGRESSION TEST ===")

    rebuilt = fit_core(
        X, S, T, D,
        old_tr, old_va,
        qmap, rmap, y, groups,
    )

    expected = soft_hierarchy(
        v13["general_fused"][folds == 1],
        v17["v17_hybrid_25"][folds == 1],
    )

    difference = np.max(
        np.abs(rebuilt - expected)
    )

    print("Maximum probability difference:", difference)

    assert np.allclose(
        rebuilt, expected,
        atol=2e-5, rtol=1e-5,
    )

    assert np.array_equal(
        rebuilt.argmax(axis=1),
        expected.argmax(axis=1),
    )

    print("PASS: V17 historical reconstruction")

    print("\n=== FULL V17 TRAINING ===")

    assert np.all(y[va] == -1)
    assert np.all(rmap[va] == -1)

    return fit_core(
        X, S, T, D,
        tr, va, qmap, rmap, y, groups,
    )
