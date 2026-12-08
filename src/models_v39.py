"""EchoGuard V39: subject-aware multiclass elastic learning."""

import numpy as np

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.benchmark_v10 import build_matrices
from src.benchmark_v18 import motion_views

LABELS = np.arange(1, 7)

EPS = 1e-8


def build_distance_views(Q):

    assert Q.ndim == 3
    assert np.isfinite(Q).all()

    indices = np.arange(len(Q))

    views = motion_views(Q)

    distances = {}

    for name in [
        "original",
        "smooth",
        "derivative",
        "invariant",
    ]:

        print(
            f"Building multiclass DTW: {name}",
            flush=True,
        )

        _, D = build_matrices(
            views[name],
            indices,
            indices,
        )

        D = np.asarray(
            np.maximum(D, 0),
            dtype=np.float32,
        )

        assert D.shape == (len(Q), len(Q))
        assert np.isfinite(D).all()

        distances[name] = D

    multiscale = (
        .5*distances["original"]
        + .3*distances["smooth"]
        + .2*distances["derivative"]
    )

    orientation = (
        .5*multiscale
        + .5*distances["invariant"]
    )

    return {
        "original": distances["original"],
        "multiscale": multiscale,
        "orientation": orientation,
    }


def distance_signature(D, query, refs, y, groups):

    """Class distances with equal subject participation."""

    assert not (
        set(groups[query])
        & set(groups[refs])
    )

    features = []

    for label in LABELS:

        class_refs = refs[y[refs] == label]

        assert len(class_refs) > 0

        subject_distances = []

        for subject in np.unique(
            groups[class_refs]
        ):

            subject_refs = class_refs[
                groups[class_refs] == subject
            ]

            values = D[
                np.ix_(query, subject_refs)
            ]

            # Each subject contributes only its
            # closest recording for this class.

            subject_distances.append(
                values.min(axis=1)
            )

        ordered = np.sort(
            np.column_stack(
                subject_distances
            ),
            axis=1,
        )

        for k in [1, 3, 7]:

            features.append(
                ordered[
                    :, :min(k, ordered.shape[1])
                ].mean(axis=1)
            )

    A = np.column_stack(features)

    assert A.shape == (len(query), 18)

    # Log-transformed absolute distances.

    absolute = np.log(
        np.maximum(A, EPS)
    )

    # Relative distance information helps
    # account for recordings that are globally
    # closer to or further from references.

    relative = (
        absolute
        - np.median(
            absolute, axis=1,
            keepdims=True,
        )
    )

    result = np.column_stack([
        absolute, relative,
    ])

    assert result.shape == (len(query), 36)
    assert np.isfinite(result).all()

    return result


def signatures(distances, query, refs, y, groups):

    result = np.column_stack([
        distance_signature(
            distances[name],
            query,
            refs,
            y,
            groups,
        )
        for name in [
            "original",
            "multiscale",
            "orientation",
        ]
    ])

    assert result.shape == (len(query), 108)

    return result


def fit_elastic(distances, tr, va, y, groups):

    """Cross-fitted similarity features and multiclass LR."""

    assert not (
        set(groups[tr])
        & set(groups[va])
    )

    assert set(y[tr]) == set(LABELS)

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    Z = np.full(
        (len(tr), 108),
        np.nan,
        dtype=np.float64,
    )

    coverage = np.zeros(
        len(tr), dtype=int
    )

    for inner_tr, inner_va in cv.split(
        np.zeros(len(tr)),
        y[tr],
        groups[tr],
    ):

        references = tr[inner_tr]
        queries = tr[inner_va]

        assert set(
            y[references]
        ) == set(LABELS)

        Z[inner_va] = signatures(
            distances,
            queries,
            references,
            y,
            groups,
        )

        coverage[inner_va] += 1

    assert np.all(coverage == 1)
    assert np.isfinite(Z).all()

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=3000,
            random_state=42,
        ),
    )

    model.fit(Z, y[tr])

    Zva = signatures(
        distances,
        va,
        tr,
        y,
        groups,
    )

    assert np.array_equal(
        model.classes_, LABELS
    )

    p = model.predict_proba(Zva)

    assert p.shape == (len(va), 6)
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1)

    return p
