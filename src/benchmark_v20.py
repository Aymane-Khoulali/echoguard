"""EchoGuard V20: frozen finalists and fresh grouped validation."""

import time
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA

from src.benchmark_v4 import (
    extra_trees,
    catboost,
    lightgbm,
)

from src.benchmark_v7 import refine
from src.benchmark_v8 import shape_svm

from src.benchmark_v10 import (
    build_matrices,
    calibrated_neighbor,
)

from src.benchmark_v13 import (
    multiclass_svm,
    full_stack,
    soft_hierarchy,
)

from src.benchmark_v14 import calibrated_kernels
from src.benchmark_v16 import calibrated_experts
from src.benchmark_v17 import nested_search
from src.benchmark_v18 import motion_views

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v20"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEEDS = {
    "fresh_a": 2031,
    "fresh_b": 2032,
}

NAMES = [
    "v8",
    "v10",
    "v13",
    "v14",
    "v16",
    "v17",
    "v18",
    "v20_consensus",
]


def macro(y, pred):

    return f1_score(
        y, pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )


def check(p, n, k):

    assert p.shape == (n, k), p.shape
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def predict(general, specialist):

    return LABELS[np.argmax(
        soft_hierarchy(general, specialist),
        axis=1,
    )]


def fit_general(X, y, tr, va):

    models = [
        extra_trees(),
        catboost(depth=5),
        lightgbm(),
    ]

    probabilities = []

    for model in models:

        model.fit(X[tr], y[tr])

        assert np.array_equal(
            model.classes_, LABELS
        )

        p = check(
            model.predict_proba(X[va]),
            len(va), 6,
        )

        probabilities.append(p)

    return check(
        np.mean(probabilities, axis=0),
        len(va), 6,
    )


def evaluate_fold(
    X, S, T, V, D_fixed, D,
    D_orientation,
    tr, va, qmap, rmap,
    y, groups, sites,
):

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    assert set(y[tr]) == set(LABELS)

    pair_tr = tr[np.isin(y[tr], PAIR)]

    assert set(y[pair_tr]) == {4, 5}

    # Original V4 general ensemble.
    print("  Training general ensemble...", flush=True)

    general = fit_general(
        X, y, tr, va
    )

    # V8 shape specialist.
    model = shape_svm(
        S[pair_tr],
        y[pair_tr],
        groups[pair_tr],
    )

    assert np.array_equal(
        model.classes_, PAIR
    )

    p_shape = check(
        model.predict_proba(S[va]),
        len(va), 2,
    )

    # V10 temporal specialist.
    p_dtw = check(
        calibrated_neighbor(
            D, pair_tr, va,
            qmap, rmap, y, groups,
        ),
        len(va), 2,
    )

    s10 = (p_shape + p_dtw) / 2

    pred8 = refine(
        general, p_shape, weight=0.5
    )

    pred10 = refine(
        general, s10, weight=0.5
    )

    # V13 nested stack.
    print("  Training V13 hierarchy...", flush=True)

    s13 = full_stack(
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

    p_shape_general = check(
        shape_general.predict_proba(S[va]),
        len(va), 6,
    )

    p_temporal_general = check(
        temporal_general.predict_proba(T[va]),
        len(va), 6,
    )

    g13 = check(
        0.8 * general
        + 0.1 * p_shape_general
        + 0.1 * p_temporal_general,
        len(va), 6,
    )

    # V14 elastic kernel specialist.
    print("  Training elastic experts...", flush=True)

    kernels, _ = calibrated_kernels(
        S, D_fixed, D,
        pair_tr, va, rmap, y, groups,
    )

    s14 = (
        s13 + kernels["elastic"]
    ) / 2

    # V16 uniform hybrid.
    balanced, _ = calibrated_experts(
        S, D,
        pair_tr, va, rmap,
        y, groups, sites,
    )

    uniform = (
        balanced["uniform_shape"]
        + balanced["uniform_elastic"]
    ) / 2

    s16 = (
        0.75 * s13 + 0.25 * uniform
    )

    # V17 nested kernel selection.
    print("  Running nested kernel search...", flush=True)

    tuned, parameters = nested_search(
        S, T, V, D,
        pair_tr, va, rmap, y, groups,
    )

    tuned_ensemble = (
        tuned["morphology"]
        + tuned["elastic"]
    ) / 2

    s17 = (
        0.75 * s13
        + 0.25 * tuned_ensemble
    )

    # V18 orientation-aware temporal specialist.
    orientation = check(
        calibrated_neighbor(
            D_orientation,
            pair_tr, va,
            qmap, rmap, y, groups,
        ),
        len(va), 2,
    )

    s18 = (
        0.75 * s13 + 0.25 * orientation
    )

    # V20: frozen conservative consensus.
    s20 = (
        s13 + s14 + s17 + s18
    ) / 4

    specialists = {
        "v13": s13,
        "v14": s14,
        "v16": s16,
        "v17": s17,
        "v18": s18,
        "v20_consensus": s20,
    }

    predictions = {
        "v8": pred8,
        "v10": pred10,
    }

    for name, p in specialists.items():

        check(p, len(va), 2)
        predictions[name] = predict(g13, p)

    probabilities = {
        name: soft_hierarchy(g13, p)
        for name, p in specialists.items()
    }

    return (
        predictions,
        probabilities,
        general,
        parameters,
    )


def summarize_predictions(y, pred, baseline):

    cm = confusion_matrix(
        y, pred, labels=LABELS
    )

    errors = int(np.sum(y != pred))

    pair_errors = int(
        cm[3, 4] + cm[4, 3]
    )

    return {
        "pooled_f1": macro(y, pred),
        "total_errors": errors,
        "pair_errors": pair_errors,
        "other_errors": errors - pair_errors,
        "fall_recall": (
            cm[5, 5] / cm[5].sum()
        ),
        "false_falls": int(np.sum(
            (y != 6) & (pred == 6)
        )),
        "corrected_vs_v10": int(np.sum(
            (baseline != y) & (pred == y)
        )),
        "new_errors_vs_v10": int(np.sum(
            (baseline == y) & (pred != y)
        )),
    }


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

    def load_cache(relative):

        cache = np.load(
            OUTPUT / relative,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], ids
        )

        return cache

    baseline = load_cache(
        "validation_v1/baseline_train_features.npz"
    )["X"]

    V2 = load_cache(
        "features_v2/train_features.npz"
    )["X"]

    V = load_cache(
        "features_v3/train_features.npz"
    )["X"]

    S = load_cache(
        "features_v8/train_features.npz"
    )["X"]

    sequences = load_cache(
        "features_v10/train_sequences.npz"
    )["X"]

    X = np.column_stack([
        baseline, V2, V
    ])

    T = sequences.reshape(len(y), -1)

    assert X.shape == (1331, 766)
    assert S.shape == (1331, 992)
    assert V.shape == (1331, 280)
    assert sequences.shape == (1331, 32, 19)

    for a in [X, S, V, T]:
        assert np.isfinite(a).all()

    print("=== ECHOGUARD V20 FRESH VALIDATION ===")
    print("Finalists:", NAMES)
    print("Fresh seeds:", SEEDS)
    print("General features:", X.shape)

    refs = np.flatnonzero(
        np.isin(y, PAIR)
    )

    qmap = np.arange(len(y))

    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    assert len(refs) == 472

    views = motion_views(sequences)

    print("\nComputing original distances...", flush=True)

    D_fixed, D = build_matrices(
        views["original"], qmap, refs
    )

    transformed = {}

    for name in [
        "smooth", "derivative", "invariant"
    ]:

        print(
            f"\nComputing {name} distances...",
            flush=True,
        )

        _, d = build_matrices(
            views[name], qmap, refs
        )

        transformed[name] = np.maximum(d, 0)

    multiscale = (
        0.50 * np.maximum(D, 0)
        + 0.30 * transformed["smooth"]
        + 0.20 * transformed["derivative"]
    )

    D_orientation = (
        0.50 * multiscale
        + 0.50 * transformed["invariant"]
    )

    def run_fold(tr, va):

        return evaluate_fold(
            X, S, T, V,
            D_fixed, D, D_orientation,
            tr, va, qmap, rmap,
            y, groups, sites,
        )

    # ===================================================
    # Regression test: reconstruct original fold 1.
    # Historical caches are used only for verification.
    # ===================================================

    print(
        "\n=== ORIGINAL FOLD REGRESSION TEST ===",
        flush=True,
    )

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    folds = original["folds"]

    tr = np.flatnonzero(folds != 1)
    va = np.flatnonzero(folds == 1)

    predictions, _, general, _ = run_fold(
        tr, va
    )

    historical_general = (
        original["equal_weight_ensemble"][va]
    )

    delta = np.max(np.abs(
        general - historical_general
    ))

    print(
        "V4 maximum probability difference:",
        float(delta),
    )

    assert np.allclose(
        general,
        historical_general,
        atol=2e-5,
        rtol=1e-5,
    ), "V4 reconstruction mismatch"

    references = {
        "v8": (
            "robustness_v10", "v8"
        ),
        "v10": (
            "robustness_v10", "v10"
        ),
        "v13": (
            "benchmark_v13", "v13_full_soft"
        ),
        "v14": (
            "benchmark_v14", "v14_elastic_hybrid"
        ),
        "v16": (
            "benchmark_v16", "v16_uniform_hybrid"
        ),
        "v17": (
            "benchmark_v17", "v17_hybrid_25"
        ),
        "v18": (
            "benchmark_v18", "v18_orientation_hybrid"
        ),
    }

    for name, (folder, column) in references.items():

        ref = pd.read_csv(
            OUTPUT / folder / "oof_original.csv"
        )

        assert ref.sample_id.is_unique

        ref = ref.set_index(
            "sample_id"
        ).loc[meta.sample_id]

        for field in [
            "label", "subject_id", "site"
        ]:

            assert np.array_equal(
                ref[field].to_numpy(),
                meta[field].to_numpy(),
            )

        expected = ref[column].to_numpy()[va]

        mismatch = int(np.sum(
            predictions[name] != expected
        ))

        print(
            f"{name}: mismatches={mismatch}, "
            f"F1={macro(y[va], predictions[name]):.6f}"
        )

        assert mismatch == 0, (
            f"{name} reconstruction mismatch"
        )

    print("PASS: historical finalists reproduced.")

    # ===================================================
    # Fresh validation: no historical probabilities used.
    # ===================================================

    fold_rows = []
    summary_rows = []
    parameter_rows = []

    for protocol, seed in SEEDS.items():

        print(
            f"\n=== {protocol.upper()} "
            f"(seed={seed}) ===",
            flush=True,
        )

        cv = GroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )

        splits = list(
            cv.split(X, y, groups)
        )

        fresh_assignments = np.full(
            len(y), -1, dtype=int
        )

        for f, (_, va) in enumerate(splits, 1):
            fresh_assignments[va] = f

        # Confirm this is not merely the original
        # partition with different fold numbers.
        same_old = (
            folds[:, None] == folds[None, :]
        )

        same_new = (
            fresh_assignments[:, None]
            == fresh_assignments[None, :]
        )

        assert not np.array_equal(
            same_old, same_new
        )

        predictions_oof = {
            name: np.full(
                len(y), -1, dtype=int
            )
            for name in NAMES
        }

        coverage = np.zeros(
            len(y), dtype=int
        )

        for fold, (tr, va) in enumerate(
            splits, 1
        ):

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[va]) == set(LABELS)

            print(
                f"\nFold {fold}: "
                f"{len(np.unique(groups[tr]))} train subjects, "
                f"{len(np.unique(groups[va]))} validation subjects",
                flush=True,
            )

            predictions, _, _, parameters = (
                run_fold(tr, va)
            )

            for row in parameters:

                parameter_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    **row,
                })

            for name in NAMES:

                pred = predictions[name]

                predictions_oof[name][va] = pred

                score = macro(y[va], pred)

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                print(
                    f"{name}: F1={score:.6f}",
                    flush=True,
                )

            coverage[va] += 1

            print(
                f"Fold duration: "
                f"{time.perf_counter()-fold_start:.2f}s",
                flush=True,
            )

        assert np.all(coverage == 1)

        frame = meta.copy()

        frame["fold"] = fresh_assignments

        for name, pred in predictions_oof.items():

            assert set(pred).issubset(
                set(LABELS)
            )

            frame[name] = pred

            scores = np.array([
                r["macro_f1"]
                for r in fold_rows
                if r["protocol"] == protocol
                and r["model"] == name
            ])

            summary_rows.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                **summarize_predictions(
                    y, pred,
                    predictions_oof["v10"],
                ),
            })

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

    details = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows)
    parameters = pd.DataFrame(parameter_rows)

    details.to_csv(
        DEST / "fold_metrics.csv",
        index=False,
    )

    summary.to_csv(
        DEST / "model_comparison.csv",
        index=False,
    )

    parameters.to_csv(
        DEST / "selected_parameters.csv",
        index=False,
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["fresh_average"] = (
        ranking.fresh_a + ranking.fresh_b
    ) / 2

    ranking["gain_vs_v10_pp"] = (
        ranking["fresh_average"]
        - ranking.loc["v10", "fresh_average"]
    ) * 100

    ranking = ranking.sort_values(
        "fresh_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V20 FRESH MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== FULL FRESH ROBUSTNESS COMPARISON ===")
    print(summary.to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Historical finalist reconstruction: PASS")
    print("Fresh grouped partitions: 2")
    print("Fresh outer folds: 10")
    print("Outer subject overlap: 0")
    print("Historical OOF used for fresh predictions: No")
    print("Consensus weights: frozen")
    print("Test data accessed: No")

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V20 fresh validation completed.")


if __name__ == "__main__":
    main()
