"""Fold-local supervised feature selection."""

import numpy as np
from scipy.stats import rankdata

from src.feature_audit_v33 import (
    eta_squared,
    pair_auc,
    conditional_eta,
)


def rank_features(X, y, sites, penalty=0.0):

    assert len(X) == len(y) == len(sites)

    # Remove constants based on training data only.
    valid = np.flatnonzero(
        X.max(axis=0) > X.min(axis=0)
    )

    values = X[:, valid]

    general = eta_squared(values, y)

    _, pair = pair_auc(values, y)

    n = len(valid)

    score = (
        .75*rankdata(general)/n
        + .25*rankdata(pair)/n
    )

    if penalty:

        site_effect = conditional_eta(
            values, y, sites
        )

        score -= (
            penalty*rankdata(site_effect)/n
        )

    order = valid[
        np.argsort(
            -score, kind="stable"
        )
    ]

    return order


def prune(X, order, count=512, threshold=.95):

    # Correlation is computed only among the
    # strongest training-ranked candidates.

    pool = order[:2048]

    ranks = rankdata(
        X[:, pool],
        axis=0,
    ).astype(np.float32)

    ranks -= ranks.mean(
        axis=0, keepdims=True
    )

    norms = np.linalg.norm(
        ranks, axis=0
    )

    ranks /= np.maximum(
        norms[None, :], 1e-12
    )

    correlation = np.abs(
        ranks.T @ ranks
    )

    blocked = np.zeros(
        len(pool), dtype=bool
    )

    selected = []

    for i in range(len(pool)):

        if blocked[i]:
            continue

        selected.append(pool[i])

        blocked |= (
            correlation[i] >= threshold
        )

        if len(selected) == count:
            break

    result = np.asarray(
        selected, dtype=int
    )

    assert len(result) > 0
    assert len(np.unique(result)) == len(result)

    return result


def select_features(X, y, sites, names):

    order = rank_features(
        X, y, sites
    )

    robust_order = rank_features(
        X, y, sites,
        penalty=.25,
    )

    explicit_duration = np.array([
        any(
            word in name.lower()
            for word in [
                "duration",
                "n_chirps",
                "num_chirps",
                "recording_length",
            ]
        )
        for name in names
    ])

    no_duration_order = order[
        ~explicit_duration[order]
    ]

    selected = prune(
        X, order,
        count=512,
        threshold=.95,
    )

    result = {
        "core": np.arange(766),
        "top512": order[:512],
        "pruned512": selected,
        "pruned256": selected[:256],
        "site_robust512": prune(
            X, robust_order,
            count=512,
            threshold=.95,
        ),
        "no_duration512": prune(
            X, no_duration_order,
            count=512,
            threshold=.95,
        ),
    }

    assert not np.any(
        explicit_duration[
            result["no_duration512"]
        ]
    )

    return result
