"""EchoGuard V30: nested multi-view classical stacking."""

import numpy as np

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 42
META_C = 0.10
EPS = 1e-8


def check(p, n, k):

    assert p.shape == (n, k)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def load_banks(output, ids):

    def load(path):

        cache = np.load(
            output / path,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], ids
        )

        return cache

    baseline = load(
        "validation_v1/baseline_train_features.npz"
    )["X"]

    V2 = load(
        "features_v2/train_features.npz"
    )["X"]

    V3 = load(
        "features_v3/train_features.npz"
    )["X"]

    X = np.column_stack([
        baseline, V2, V3
    ])

    S = load(
        "features_v8/train_features.npz"
    )["X"]

    T = load(
        "features_v10/train_sequences.npz"
    )["X"].reshape(len(ids), -1)

    v26 = load(
        "features_v26/train_features.npz"
    )

    G = v26["X_gabor"]

    v27 = load(
        "features_v27/train_features.npz"
    )

    U = v27["adaptive"]

    v28 = load(
        "features_v28/train_features.npz"
    )

    W = v28["X_wavelet"]

    M = v28["X_modulation"]

    v29 = load(
        "features_v29/train_features.npz"
    )

    A = v29["X_amplitude"]
    P = v29["X_phase"]

    banks = {
        "spectral": X,
        "compact": V3,
        "shape": S,
        "temporal": T,
        "gabor": G,
        "adaptive": U,
        "wavelet": np.column_stack([W, M]),
        "phase": np.column_stack([A, P]),
        "physics": np.column_stack([V3, G, W, A, P]),
    }

    for name, matrix in banks.items():

        assert matrix.ndim == 2
        assert len(matrix) == len(ids)
        assert np.isfinite(matrix).all()

        print(
            f"Feature bank {name}: {matrix.shape}"
        )

    return banks


def expert_specs(task):

    if task == "general":

        return [
            ("spectral_svm", "spectral", "svm", True),
            ("spectral_trees", "spectral", "trees", False),
            ("shape_svm", "shape", "svm", True),
            ("temporal_svm", "temporal", "svm", False),
            ("physics_svm", "physics", "svm", True),
            ("physics_trees", "physics", "trees", False),
        ]

    if task == "specialist":

        return [
            ("shape", "shape", "svm", True),
            ("spectral", "compact", "svm", True),
            ("temporal", "temporal", "svm", False),
            ("gabor", "gabor", "svm", True),
            ("adaptive", "adaptive", "svm", True),
            ("wavelet", "wavelet", "trees", False),
            ("phase", "phase", "svm", True),
        ]

    raise ValueError(task)


def fit_base(
    X, y, tr, va, classes,
    kind, scale,
):

    assert np.array_equal(
        np.unique(y[tr]), classes
    )

    if kind == "trees":

        model = ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=4,
        )

        model.fit(X[tr], y[tr])

        assert np.array_equal(
            model.classes_, classes
        )

        p = model.predict_proba(X[va])

        # Center log-probabilities within each row.
        raw = np.log(
            np.clip(p, EPS, 1)
        )

        raw -= raw.mean(
            axis=1, keepdims=True
        )

    elif kind == "svm":

        estimator = SVC(
            C=3.0,
            gamma="scale",
            kernel="rbf",
        )

        if len(classes) > 2:

            # Continuous independent class margins.
            estimator = OneVsRestClassifier(
                estimator,
                n_jobs=1,
            )

        model = (
            make_pipeline(
                StandardScaler(),
                estimator,
            )
            if scale else estimator
        )

        model.fit(X[tr], y[tr])

        assert np.array_equal(
            model.classes_, classes
        )

        raw = np.asarray(
            model.decision_function(X[va])
        )

        if raw.ndim == 1:
            raw = raw[:, None]

    else:
        raise ValueError(kind)

    assert raw.ndim == 2
    assert len(raw) == len(va)
    assert np.isfinite(raw).all()

    return raw


def base_outputs(
    banks, tr, va, y,
    classes, specs,
):

    outputs = {}

    for name, bank, kind, scale in specs:

        outputs[name] = fit_base(
            banks[bank],
            y,
            tr,
            va,
            classes,
            kind,
            scale,
        )

    return outputs


def fit_meta(X, y, classes):

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=META_C,
            max_iter=3000,
            random_state=SEED,
        ),
    )

    model.fit(X, y)

    assert np.array_equal(
        model.classes_, classes
    )

    return model


def fit_stack(
    banks, tr, va,
    y, groups, task,
):

    classes = (
        LABELS if task == "general"
        else PAIR
    )

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    specs = expert_specs(task)

    names = [spec[0] for spec in specs]

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    inner = {}

    coverage = np.zeros(
        len(tr), dtype=int
    )

    for number, (it, iv) in enumerate(
        cv.split(tr, y[tr], groups[tr]),
        1,
    ):

        inner_tr = tr[it]
        inner_va = tr[iv]

        assert not (
            set(groups[inner_tr])
            & set(groups[inner_va])
        )

        assert not (
            set(groups[inner_tr])
            & set(groups[va])
        )

        assert not (
            set(groups[inner_va])
            & set(groups[va])
        )

        print(
            f"  {task}: inner fold {number}/4",
            flush=True,
        )

        predictions = base_outputs(
            banks,
            inner_tr,
            inner_va,
            y,
            classes,
            specs,
        )

        for name in names:

            raw = predictions[name]

            if name not in inner:

                inner[name] = np.full(
                    (len(tr), raw.shape[1]),
                    np.nan,
                )

            inner[name][iv] = raw

        coverage[iv] += 1

    assert np.all(coverage == 1)

    for raw in inner.values():
        assert np.isfinite(raw).all()

    print(
        f"  {task}: refitting outer experts",
        flush=True,
    )

    outer = base_outputs(
        banks, tr, va,
        y, classes, specs,
    )

    # Independently calibrated equal-weight
    # expert combination: control architecture.

    calibrated = {}

    for name in names:

        calibrator = fit_meta(
            inner[name],
            y[tr],
            classes,
        )

        calibrated[name] = check(
            calibrator.predict_proba(
                outer[name]
            ),
            len(va),
            len(classes),
        )

    equal = np.mean(
        list(calibrated.values()),
        axis=0,
    )

    # Learned combination using raw expert
    # margins and tree log-probabilities.

    train_meta = np.column_stack([
        inner[name]
        for name in names
    ])

    val_meta = np.column_stack([
        outer[name]
        for name in names
    ])

    meta = fit_meta(
        train_meta,
        y[tr],
        classes,
    )

    stacked = check(
        meta.predict_proba(val_meta),
        len(va),
        len(classes),
    )

    return {
        "equal": check(
            equal, len(va), len(classes)
        ),
        "stacked": stacked,
        "experts": calibrated,
    }


def fit_v30(banks, tr, va, y, groups):

    pair_tr = tr[np.isin(y[tr], PAIR)]

    general = fit_stack(
        banks,
        tr, va,
        y, groups,
        "general",
    )

    specialist = fit_stack(
        banks,
        pair_tr, va,
        y, groups,
        "specialist",
    )

    return general, specialist
