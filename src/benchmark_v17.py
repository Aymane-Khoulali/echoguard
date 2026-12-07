"""EchoGuard V17: nested grouped kernel optimization."""

import time
import numpy as np
import pandas as pd

from itertools import product

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.features_v2 import ROOT, DATA
from src.benchmark_v10 import build_matrices
from src.benchmark_v13 import soft_hierarchy
from src.benchmark_v14 import positive_embedding

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v17"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 42
EPS = 1e-10

C_VALUES = (1.0, 3.0, 10.0, 30.0)
GAMMA_VALUES = (0.5, 1.0, 2.0)

FAMILIES = (
    "shape",
    "shape_temporal",
    "shape_spectral",
    "elastic",
)

GRID = list(product(
    FAMILIES,
    GAMMA_VALUES,
    C_VALUES,
))

assert len(GRID) == 48


def macro(y, pred, labels=LABELS):

    return f1_score(
        y, pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


def check(p, n, k):

    assert p.shape == (n, k)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def normalize_distances(a, b, groups):

    a = np.maximum(
        (a + a.T) / 2, 0
    )

    b = np.maximum(b, 0)

    np.fill_diagonal(a, 0)

    mask = (
        (groups[:, None] != groups[None, :])
        & (a > EPS)
    )

    assert mask.any()

    scale = float(
        np.median(a[mask])
    )

    assert scale > EPS

    return a / scale, b / scale


def feature_distances(
    X, tr, va, groups, standardize=True
):

    if standardize:

        scaler = StandardScaler()

        a = scaler.fit_transform(X[tr])
        b = scaler.transform(X[va])

    else:

        a = X[tr]
        b = X[va]

    a = a.astype(np.float64)
    b = b.astype(np.float64)

    return normalize_distances(
        euclidean_distances(
            a, a, squared=True
        ),
        euclidean_distances(
            b, a, squared=True
        ),
        groups[tr],
    )


def kernel_blocks(
    S, T, V, D,
    tr, va, rmap, groups,
):

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    assert np.all(rmap[tr] >= 0)

    blocks = {
        "shape": feature_distances(
            S, tr, va, groups
        ),
        "temporal": feature_distances(
            T, tr, va, groups,
            standardize=False,
        ),
        "spectral": feature_distances(
            V, tr, va, groups
        ),
        "elastic": normalize_distances(
            D[np.ix_(
                tr, rmap[tr]
            )].astype(np.float64),
            D[np.ix_(
                va, rmap[tr]
            )].astype(np.float64),
            groups[tr],
        ),
    }

    return blocks


def construct_kernel(blocks, family, gamma):

    members = {
        "shape": ["shape"],
        "shape_temporal": [
            "shape", "temporal"
        ],
        "shape_spectral": [
            "shape", "spectral"
        ],
        "elastic": ["elastic"],
    }[family]

    K = sum(
        np.exp(-gamma * blocks[m][0])
        for m in members
    ) / len(members)

    Q = sum(
        np.exp(-gamma * blocks[m][1])
        for m in members
    ) / len(members)

    if family == "elastic":

        a, b, _, _ = positive_embedding(K, Q)

        K = a @ a.T
        Q = b @ a.T

    K = (K + K.T) / 2

    assert np.isfinite(K).all()
    assert np.isfinite(Q).all()

    return K, Q


def grid_scores(
    S, T, V, D,
    tr, va, rmap, y, groups,
    configurations,
):

    assert set(y[tr]) == {4, 5}

    blocks = kernel_blocks(
        S, T, V, D,
        tr, va, rmap, groups,
    )

    matrices = {}
    scores = {}

    for config in configurations:

        family, gamma, c = config

        key = (family, gamma)

        if key not in matrices:

            matrices[key] = construct_kernel(
                blocks, family, gamma
            )

        K, Q = matrices[key]

        model = SVC(
            C=c,
            kernel="precomputed",
        )

        model.fit(K, y[tr])

        assert np.array_equal(
            model.classes_, PAIR
        )

        score = model.decision_function(Q)

        assert score.shape == (len(va),)
        assert np.isfinite(score).all()

        scores[config] = score

    return scores


def selection_metrics(y, score):

    pred = np.where(score >= 0, 5, 4)

    return (
        float(macro(y, pred, PAIR)),
        float(roc_auc_score(y == 5, score)),
    )


def nested_search(
    S, T, V, D,
    train, validation,
    rmap, y, groups,
):

    assert not (
        set(groups[train])
        & set(groups[validation])
    )

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    inner = {
        config: np.full(len(train), np.nan)
        for config in GRID
    }

    coverage = np.zeros(
        len(train), dtype=int
    )

    for it, iv in cv.split(
        train, y[train], groups[train]
    ):

        tr = train[it]
        va = train[iv]

        scores = grid_scores(
            S, T, V, D,
            tr, va, rmap, y, groups,
            GRID,
        )

        for config, score in scores.items():

            inner[config][iv] = score

        coverage[iv] += 1

    assert np.all(coverage == 1)

    for score in inner.values():
        assert np.isfinite(score).all()

    metrics = {
        config: selection_metrics(
            y[train], score
        )
        for config, score in inner.items()
    }

    # Select independently from morphological
    # and elastic kernel families.
    morphology_grid = [
        config for config in GRID
        if config[0] != "elastic"
    ]

    elastic_grid = [
        config for config in GRID
        if config[0] == "elastic"
    ]

    selected = {
        "morphology": max(
            morphology_grid,
            key=lambda cfg: metrics[cfg],
        ),
        "elastic": max(
            elastic_grid,
            key=lambda cfg: metrics[cfg],
        ),
    }

    outer_scores = grid_scores(
        S, T, V, D,
        train, validation,
        rmap, y, groups,
        list(selected.values()),
    )

    probabilities = {}
    selected_rows = []

    for expert, config in selected.items():

        calibrator = LogisticRegression(
            C=10.0,
            max_iter=2000,
            random_state=SEED,
        )

        calibrator.fit(
            inner[config].reshape(-1, 1),
            y[train],
        )

        assert np.array_equal(
            calibrator.classes_, PAIR
        )

        probabilities[expert] = check(
            calibrator.predict_proba(
                outer_scores[config].reshape(-1, 1)
            ),
            len(validation), 2,
        )

        family, gamma, c = config
        inner_f1, inner_auc = metrics[config]

        selected_rows.append({
            "expert": expert,
            "family": family,
            "gamma_multiplier": gamma,
            "C": c,
            "inner_f1": inner_f1,
            "inner_auc": inner_auc,
        })

    return probabilities, selected_rows


def predict(general, specialist):

    return LABELS[np.argmax(
        soft_hierarchy(general, specialist),
        axis=1,
    )]


def main():

    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    def load_cache(relative_path):

        cache = np.load(
            OUTPUT / relative_path,
            allow_pickle=False,
        )

        assert np.array_equal(
            ids, cache["sample_ids"]
        )

        return cache

    S = load_cache(
        "features_v8/train_features.npz"
    )["X"]

    X = load_cache(
        "features_v10/train_sequences.npz"
    )["X"]

    V = load_cache(
        "features_v3/train_features.npz"
    )["X"]

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    assert S.shape == (1331, 992)
    assert X.shape == (1331, 32, 19)
    assert V.shape == (1331, 280)

    for a in [S, X, V]:
        assert np.isfinite(a).all()

    T = X.reshape(len(y), -1)

    pair_mask = np.isin(y, PAIR)
    refs = np.flatnonzero(pair_mask)

    assert len(refs) == 472

    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    print("=== ECHOGUARD V17 NESTED OPTIMIZATION ===")
    print("Configurations:", len(GRID))
    print("Morphological configurations: 36")
    print("Elastic configurations: 12")
    print("Inner folds: 4")

    _, D = build_matrices(
        X, np.arange(len(y)), refs
    )

    assert D.shape == (len(y), len(refs))
    assert np.isfinite(D).all()

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv"
    ).set_index("sample_id").loc[meta.sample_id]

    assert np.array_equal(
        alternative.label.to_numpy(), y
    )

    assert np.array_equal(
        alternative.subject_id.to_numpy(),
        groups,
    )

    protocols = {}

    for name, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        assert set(folds) == set(range(1, 6))

        protocols[name] = [
            (
                str(f),
                np.flatnonzero(folds != f),
                np.flatnonzero(folds == f),
            )
            for f in range(1, 6)
        ]

    protocols["unseen_site"] = []

    for site in sorted(set(sites)):

        va = np.flatnonzero(sites == site)

        tr = np.flatnonzero(
            (sites != site)
            & ~np.isin(groups, groups[va])
        )

        assert site not in set(sites[tr])

        protocols["unseen_site"].append(
            (str(site), tr, va)
        )

    names = [
        "v13_control",
        "v14_control",
        "v16_control",
        "v17_morphology",
        "v17_elastic",
        "v17_tuned_ensemble",
        "v17_hybrid_25",
        "v17_hybrid_50",
    ]

    fold_rows = []
    summary_rows = []
    search_rows = []

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        v13 = load_cache(
            f"benchmark_v13/probabilities_{protocol}.npz"
        )

        v14 = load_cache(
            f"benchmark_v14/probabilities_{protocol}.npz"
        )

        v16 = load_cache(
            f"benchmark_v16/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            v13["general_classes"], LABELS
        )

        assert np.array_equal(
            v13["specialist_classes"], PAIR
        )

        for cache in [v14, v16]:

            assert np.array_equal(
                cache["classes"], PAIR
            )

        general = check(
            v13["general_fused"], len(y), 6
        )

        stack = check(
            v13["specialist_all"], len(y), 2
        )

        controls = {
            "v13_control": stack,
            "v14_control": check(
                v14["v14_elastic_hybrid"],
                len(y), 2,
            ),
            "v16_control": check(
                v16["v16_uniform_hybrid"],
                len(y), 2,
            ),
        }

        references = [
            (
                "v13_control",
                "benchmark_v13",
                "v13_full_soft",
            ),
            (
                "v14_control",
                "benchmark_v14",
                "v14_elastic_hybrid",
            ),
            (
                "v16_control",
                "benchmark_v16",
                "v16_uniform_hybrid",
            ),
        ]

        for name, folder, column in references:

            ref = pd.read_csv(
                OUTPUT / folder
                / f"oof_{protocol}.csv"
            ).set_index("sample_id").loc[meta.sample_id]

            assert np.array_equal(
                ref.label.to_numpy(), y
            )

            assert np.array_equal(
                ref.subject_id.to_numpy(),
                groups,
            )

            assert np.array_equal(
                predict(general, controls[name]),
                ref[column].to_numpy(),
            )

        old = predict(general, stack)

        outputs = {
            name: np.full((len(y), 2), np.nan)
            for name in names
        }

        for name, p in controls.items():
            outputs[name] = p.copy()

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            print(
                f"\nFold/site: {fold}",
                flush=True,
            )

            probs, choices = nested_search(
                S, T, V, D,
                pair_tr, va,
                rmap, y, groups,
            )

            for row in choices:

                search_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    **row,
                })

                print(
                    f"Selected {row['expert']}: "
                    f"{row['family']}, "
                    f"C={row['C']}, "
                    f"gamma={row['gamma_multiplier']}, "
                    f"inner F1={row['inner_f1']:.6f}"
                )

            morphology = probs["morphology"]
            elastic = probs["elastic"]

            tuned = (morphology + elastic) / 2

            outputs["v17_morphology"][va] = morphology
            outputs["v17_elastic"][va] = elastic
            outputs["v17_tuned_ensemble"][va] = tuned

            outputs["v17_hybrid_25"][va] = (
                0.75 * stack[va] + 0.25 * tuned
            )

            outputs["v17_hybrid_50"][va] = (
                0.50 * stack[va] + 0.50 * tuned
            )

            observed = np.unique(y[va])

            for name in names:

                p = check(
                    outputs[name][va], len(va), 2
                )

                pred = predict(general[va], p)

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                print(f"{name}: F1={score:.6f}")

            coverage[va] += 1

            print(
                f"Fold duration: "
                f"{time.perf_counter()-fold_start:.2f}s",
                flush=True,
            )

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name, p in outputs.items():

            p = check(p, len(y), 2)

            pred = predict(general, p)
            frame[name] = pred

            scores = np.array([
                r["macro_f1"]
                for r in fold_rows
                if r["protocol"] == protocol
                and r["model"] == name
            ])

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            errors = int(np.sum(pred != y))
            pair_errors = int(cm[3, 4] + cm[4, 3])

            summary_rows.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "pair_errors": pair_errors,
                "other_errors": errors - pair_errors,
                "total_errors": errors,
                "fall_recall": (
                    cm[5, 5] / cm[5].sum()
                ),
                "false_falls": int(np.sum(
                    (y != 6) & (pred == 6)
                )),
                "corrected_vs_v13": int(np.sum(
                    (old != y) & (pred == y)
                )),
                "new_errors_vs_v13": int(np.sum(
                    (old == y) & (pred != y)
                )),
            })

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=PAIR,
            **outputs,
        )

    details = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows)
    search = pd.DataFrame(search_rows)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    search.to_csv(
        DEST / "selected_parameters.csv", index=False
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original + ranking.alternative
    ) / 2

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V17 PARAMETER SELECTION ===")

    print(
        search.groupby([
            "expert",
            "family",
            "gamma_multiplier",
            "C",
        ]).size()
        .sort_values(ascending=False)
        .to_string()
    )

    print("\n=== V17 MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== FULL ROBUSTNESS COMPARISON ===")
    print(summary.to_string(index=False))

    site_comparison = details[
        details.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    site_comparison.to_csv(
        DEST / "site_comparison.csv"
    )

    print("\n=== UNSEEN-SITE COMPARISON ===")
    print(site_comparison.to_string())

    print("\n=== FINAL VERIFICATION ===")
    print("V13, V14 and V16 controls reproduced: YES")
    print("Configurations per outer fold: 48")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner subject leakage: 0")
    print("Hyperparameter selection: inner folds only")
    print("Preprocessing: training folds only")
    print("Calibration: grouped inner predictions")
    print("Test data accessed: No")

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V17 nested optimization completed.")


if __name__ == "__main__":
    main()
