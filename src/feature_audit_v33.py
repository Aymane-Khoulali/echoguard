"""EchoGuard V33: individual feature investigation.

Training-only descriptive analysis.
Global audit rankings must not be reused as
feature selectors in cross-validation.
"""

import time
import numpy as np
import pandas as pd

from scipy.stats import rankdata

from src.features_v2 import ROOT, DATA

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "feature_audit_v33"

EPS = 1e-12
LABELS = np.arange(1, 7)
BLOCK = 256


def load_features(meta):

    ids = meta.sample_id.to_numpy(dtype=str)

    matrices = []
    names = []
    families = []

    def add(family, X, feature_names=None):

        X = np.asarray(X, dtype=np.float32)
        X = X.reshape(len(ids), -1)

        assert np.isfinite(X).all()

        if feature_names is None:
            feature_names = [
                f"feature_{i:04d}"
                for i in range(X.shape[1])
            ]

        assert len(feature_names) == X.shape[1]

        matrices.append(X)

        names.extend([
            f"{family}::{i:04d}::{name}"
            for i, name in enumerate(feature_names)
        ])

        families.extend(
            [family] * X.shape[1]
        )

        print(f"{family}: {X.shape}", flush=True)

    def load(path):

        cache = np.load(
            OUTPUT / path,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"].astype(str),
            ids,
        ), f"Sample alignment failure: {path}"

        return cache

    def add_cache(family, path, key="X",
                  names_key="feature_names"):

        cache = load(path)

        feature_names = (
            cache[names_key]
            if names_key in cache.files
            else None
        )

        add(family, cache[key], feature_names)

    add_cache(
        "baseline",
        "validation_v1/baseline_train_features.npz",
    )

    add_cache(
        "spectral",
        "features_v2/train_features.npz",
    )

    add_cache(
        "temporal_spectral",
        "features_v3/train_features.npz",
    )

    add_cache(
        "morphology",
        "features_v8/train_features.npz",
    )

    sequence = load(
        "features_v10/train_sequences.npz"
    )["X"]

    assert sequence.shape == (1331, 32, 19)

    add(
        "temporal_sequence",
        sequence,
        [
            f"time_{t:02d}_channel_{c:02d}"
            for t in range(32)
            for c in range(19)
        ],
    )

    c26 = load(
        "features_v26/train_features.npz"
    )

    add(
        "gabor",
        c26["X_gabor"],
        c26["gabor_names"]
        if "gabor_names" in c26.files else None,
    )

    add(
        "cadence",
        c26["X_modulation"],
        c26["modulation_names"]
        if "modulation_names" in c26.files else None,
    )

    c27 = load(
        "features_v27/train_features.npz"
    )

    for method in ["standard", "low", "adaptive"]:

        add(
            f"clutter_{method}",
            c27[method],
            c27["feature_names"],
        )

    c28 = load(
        "features_v28/train_features.npz"
    )

    add(
        "wavelet",
        c28["X_wavelet"],
        c28["wavelet_names"],
    )

    add(
        "wavelet_modulation",
        c28["X_modulation"],
        c28["modulation_names"],
    )

    c29 = load(
        "features_v29/train_features.npz"
    )

    add(
        "amplitude",
        c29["X_amplitude"],
        c29["amplitude_names"],
    )

    add(
        "coherent_phase",
        c29["X_phase"],
        c29["phase_names"],
    )

    physical = pd.read_csv(
        OUTPUT / "dataset_audit_v32"
        / "recording_statistics.csv",
        dtype={"sample_id": str},
    )

    assert physical.sample_id.is_unique
    assert set(physical.sample_id) == set(ids)

    physical = physical.set_index(
        "sample_id"
    ).loc[ids]

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            physical[col].to_numpy(),
            meta[col].to_numpy(),
        )

    columns = [
        c for c in physical.columns
        if c not in {
            "label", "subject_id",
            "site", "activity",
        }
    ]

    assert len(columns) == 23

    add(
        "physical_audit",
        physical[columns].to_numpy(),
        columns,
    )

    X = np.column_stack(matrices)

    assert X.shape == (1331, 9659)
    assert len(set(names)) == len(names)

    return (
        X,
        np.asarray(names),
        np.asarray(families),
    )


def eta_squared(X, labels):

    """Fraction of variance between groups."""

    X = np.asarray(X, dtype=np.float64)

    center = X.mean(axis=0)

    total = np.sum(
        (X-center)**2,
        axis=0,
    )

    between = np.zeros(X.shape[1])

    for label in np.unique(labels):

        group = X[labels == label]

        between += len(group) * (
            group.mean(axis=0)-center
        )**2

    result = np.divide(
        between,
        total,
        out=np.zeros_like(between),
        where=total > EPS,
    )

    return np.clip(result, 0, 1)


def conditional_eta(X, y, groups):

    """Group-associated variation within classes.

    Descriptive association, not causal attribution.
    """

    between = np.zeros(X.shape[1])
    total = np.zeros(X.shape[1])

    for label in LABELS:

        mask = y == label

        values = X[mask].astype(np.float64)

        centered = values-values.mean(axis=0)

        total += np.sum(
            centered**2, axis=0
        )

        class_groups = groups[mask]

        for group in np.unique(class_groups):

            rows = centered[class_groups == group]

            between += len(rows)*rows.mean(axis=0)**2

    return np.clip(
        np.divide(
            between,
            total,
            out=np.zeros_like(between),
            where=total > EPS,
        ),
        0,
        1,
    )


def pair_auc(X, y):

    """Univariate AUC with ties handled correctly."""

    pair = np.isin(y, [4, 5])

    ranks = rankdata(
        X[pair], axis=0,
        method="average",
    )

    labels = y[pair]

    positive = labels == 4

    n4 = positive.sum()
    n5 = (~positive).sum()

    u = (
        ranks[positive].sum(axis=0)
        - n4*(n4+1)/2
    )

    auc = u/(n4*n5)

    return auc, np.maximum(auc, 1-auc)


def paired_consistency(X, y, groups, auc):

    """Within-subject median contrast."""

    differences = []

    for subject in np.unique(groups):

        picking = X[
            (groups == subject) & (y == 4)
        ]

        drinking = X[
            (groups == subject) & (y == 5)
        ]

        if len(picking) and len(drinking):

            differences.append(
                np.median(picking, axis=0)
                - np.median(drinking, axis=0)
            )

    D = np.asarray(differences)

    assert len(D) == 80

    # Direction is descriptive and estimated
    # from all labeled training recordings.

    direction = np.where(
        auc >= .5, 1.0, -1.0
    )

    oriented = D*direction[None, :]

    consistency = (
        np.mean(oriented > 0, axis=0)
        + .5*np.mean(oriented == 0, axis=0)
    )

    return consistency


def fold_stability(X, y, groups, meta):

    original = np.load(
        OUTPUT / "benchmark_v4"
        / "oof_probabilities.npz",
        allow_pickle=False,
    )

    ids = meta.sample_id.to_numpy(dtype=str)

    assert np.array_equal(
        original["sample_ids"].astype(str), ids
    )

    assert np.array_equal(
        original["labels"], y
    )

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1"
        / "oof_predictions.csv",
        dtype={"sample_id": str},
    )

    assert alternative.sample_id.is_unique

    alternative = alternative.set_index(
        "sample_id"
    ).loc[ids]

    assert np.array_equal(
        alternative.label.to_numpy(), y
    )

    general_ranks = []
    pair_ranks = []
    pair_directions = []

    for protocol, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        assert len(np.unique(folds)) == 5

        for fold in sorted(np.unique(folds)):

            tr = folds != fold
            va = folds == fold

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            score = eta_squared(
                X[tr], y[tr]
            )

            auc, pair_score = pair_auc(
                X[tr], y[tr]
            )

            general_ranks.append(
                rankdata(-score, method="average")
                / X.shape[1]
            )

            pair_ranks.append(
                rankdata(-pair_score, method="average")
                / X.shape[1]
            )

            pair_directions.append(
                np.sign(auc-.5)
            )

            print(
                f"Stability: {protocol} fold {fold}",
                flush=True,
            )

    G = np.asarray(general_ranks)
    P = np.asarray(pair_ranks)
    D = np.asarray(pair_directions)

    assert G.shape == (10, X.shape[1])

    return {
        "general_rank_mean": G.mean(axis=0),
        "general_rank_std": G.std(axis=0),
        "general_top10_frequency": (
            G <= .10
        ).mean(axis=0),
        "pair_rank_mean": P.mean(axis=0),
        "pair_rank_std": P.std(axis=0),
        "pair_top10_frequency": (
            P <= .10
        ).mean(axis=0),
        "pair_direction_stability": np.maximum(
            (D > 0).mean(axis=0),
            (D < 0).mean(axis=0),
        ),
    }


def correlation_audit(X):

    """Exact rank-based correlations, evaluated in blocks.

    Avoid constructing the full 9659 x 9659 matrix.
    """

    ranks = rankdata(
        X, axis=0,
        method="average",
    ).astype(np.float32)

    ranks -= ranks.mean(
        axis=0, keepdims=True
    )

    norms = np.linalg.norm(
        ranks, axis=0
    )

    constant = norms <= EPS

    ranks /= np.maximum(
        norms[None, :], EPS
    )

    n = X.shape[1]

    nearest = np.full(n, -1, dtype=int)
    strongest = np.zeros(n)

    count95 = np.zeros(n, dtype=int)
    count99 = np.zeros(n, dtype=int)

    for lo in range(0, n, BLOCK):

        hi = min(lo+BLOCK, n)

        C = np.abs(
            ranks[:, lo:hi].T @ ranks
        )

        C = np.minimum(C, 1.0)

        C[:, constant] = 0

        local_rows = np.arange(hi-lo)
        global_columns = np.arange(lo, hi)

        C[local_rows, global_columns] = 0

        nearest[lo:hi] = C.argmax(axis=1)
        strongest[lo:hi] = C.max(axis=1)

        count95[lo:hi] = (
            C >= .95
        ).sum(axis=1)

        count99[lo:hi] = (
            C >= .99
        ).sum(axis=1)

        print(
            f"Correlation: {hi}/{n}",
            flush=True,
        )

    nearest[constant] = -1
    strongest[constant] = 0

    return (
        constant, nearest, strongest,
        count95, count99,
    )


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA / "train/metadata.csv",
        dtype={"sample_id": str},
    )

    assert len(meta) == 1331
    assert meta.sample_id.is_unique

    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    print("=== ECHOGUARD V33 FEATURE AUDIT ===")

    X, names, families = load_features(meta)

    print("Total feature matrix:", X.shape)

    general = eta_squared(X, y)

    auc, pair = pair_auc(X, y)

    consistency = paired_consistency(
        X, y, groups, auc
    )

    site = conditional_eta(
        X, y, sites
    )

    subject = conditional_eta(
        X, y, groups
    )

    print("\n=== FOLD STABILITY ===")

    stability = fold_stability(
        X, y, groups, meta
    )

    print("\n=== SPEARMAN REDUNDANCY ===")

    constant, nearest, correlation, c95, c99 = (
        correlation_audit(X)
    )

    partners = np.where(
        nearest >= 0,
        names[np.maximum(nearest, 0)],
        "",
    )

    audit = pd.DataFrame({
        "feature": names,
        "family": families,
        "constant": constant,
        "unique_values": [
            len(np.unique(X[:, i]))
            for i in range(X.shape[1])
        ],
        "multiclass_eta2": general,
        "picking_auc": auc,
        "pair_auc": pair,
        "paired_consistency": consistency,
        "site_conditional_eta2": site,
        "subject_conditional_eta2": subject,
        "strongest_abs_spearman": correlation,
        "most_correlated_feature": partners,
        "correlated_95": c95,
        "correlated_99": c99,
        **stability,
    })

    audit.to_csv(
        DEST / "individual_feature_audit.csv",
        index=False,
    )

    valid = audit[~audit.constant].copy()

    summary = valid.groupby("family").agg(
        features=("feature", "size"),
        median_class_eta2=("multiclass_eta2", "median"),
        best_class_eta2=("multiclass_eta2", "max"),
        median_pair_auc=("pair_auc", "median"),
        best_pair_auc=("pair_auc", "max"),
        best_subject_consistency=("paired_consistency", "max"),
        median_site_eta2=("site_conditional_eta2", "median"),
        median_subject_eta2=("subject_conditional_eta2", "median"),
        mean_general_stability=("general_top10_frequency", "mean"),
        mean_pair_stability=("pair_top10_frequency", "mean"),
    )

    summary["redundant_95_fraction"] = (
        valid.assign(
            redundant=valid.correlated_95 > 0
        ).groupby("family").redundant.mean()
    )

    summary["redundant_99_fraction"] = (
        valid.assign(
            redundant=valid.correlated_99 > 0
        ).groupby("family").redundant.mean()
    )

    summary = summary.sort_values(
        "median_pair_auc",
        ascending=False,
    )

    summary.to_csv(
        DEST / "feature_family_summary.csv"
    )

    print("\n=== FEATURE FAMILY SUMMARY ===")
    print(summary.round(4).to_string())

    columns = [
        "feature",
        "multiclass_eta2",
        "pair_auc",
        "paired_consistency",
        "site_conditional_eta2",
        "pair_top10_frequency",
        "strongest_abs_spearman",
    ]

    top_general = valid.sort_values(
        ["general_top10_frequency",
         "multiclass_eta2"],
        ascending=False,
    )

    top_pair = valid.sort_values(
        ["pair_top10_frequency",
         "pair_auc",
         "paired_consistency"],
        ascending=False,
    )

    print("\n=== TOP 25 STABLE MULTICLASS FEATURES ===")

    print(
        top_general[columns]
        .head(25).round(4)
        .to_string(index=False)
    )

    print("\n=== TOP 25 STABLE PICKING/DRINKING FEATURES ===")

    print(
        top_pair[columns]
        .head(25).round(4)
        .to_string(index=False)
    )

    print("\n=== TOP 15 SITE-SENSITIVE FEATURES ===")

    print(
        valid.sort_values(
            "site_conditional_eta2",
            ascending=False,
        )[columns].head(15)
        .round(4).to_string(index=False)
    )

    top_general.head(100).to_csv(
        DEST / "top_multiclass_features.csv",
        index=False,
    )

    top_pair.head(100).to_csv(
        DEST / "top_pair_features.csv",
        index=False,
    )

    print("\n=== REDUNDANCY SUMMARY ===")

    print("Constant features:", constant.sum())

    print(
        "Features with correlation >= .95:",
        np.sum(c95 > 0),
    )

    print(
        "Features with correlation >= .99:",
        np.sum(c99 > 0),
    )

    print(
        "Unique highly correlated pairs >= .95:",
        c95.sum()//2,
    )

    print(
        "Unique highly correlated pairs >= .99:",
        c99.sum()//2,
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Training recordings:", len(X))
    print("Features individually audited:", X.shape[1])
    print("Feature families:", len(set(families)))
    print("Grouped training partitions examined: 10")
    print("External data: No")
    print("Test data accessed: No")
    print("Model fitting: No")
    print("Global rankings for exploration only")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V33 feature audit completed.")


if __name__ == "__main__":
    main()
