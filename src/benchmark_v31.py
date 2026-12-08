"""EchoGuard V31: frozen V30 finalist evaluation.

Additional subject-grouped partitions from V20.
No test access or hyperparameter search.
"""

import time
import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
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
from src.benchmark_v18 import motion_views
from src.benchmark_v20 import fit_general
from src.benchmark_v26 import macro
from src.models_v30 import (
    LABELS, PAIR, check,
    load_banks, fit_v30,
)
from src.benchmark_v30 import candidates

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v31"

FINALISTS = [
    "v18_control",
    "anchored_full",
    "independent_stacked",
    "independent_equal",
]


def fit_reference(
    X, S, T, D, D_orientation,
    tr, va, qmap, rmap, y, groups,
):
    """Reconstruct V18 general and specialist components."""

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    pair_tr = tr[np.isin(y[tr], PAIR)]

    assert np.array_equal(
        np.unique(y[tr]), LABELS
    )

    general = fit_general(
        X, y, tr, va
    )

    shape = shape_svm(
        S[pair_tr],
        y[pair_tr],
        groups[pair_tr],
    )

    assert np.array_equal(
        shape.classes_, PAIR
    )

    p_shape = check(
        shape.predict_proba(S[va]),
        len(va), 2,
    )

    stack = full_stack(
        S, D, pair_tr, va,
        qmap, rmap, y, groups,
        p_shape,
    )

    general_shape = multiclass_svm(
        S[tr], y[tr], groups[tr],
        scale=True,
    )

    general_temporal = multiclass_svm(
        T[tr], y[tr], groups[tr],
        scale=False,
    )

    assert np.array_equal(
        general_shape.classes_, LABELS
    )

    assert np.array_equal(
        general_temporal.classes_, LABELS
    )

    g = check(
        .8*general
        + .1*general_shape.predict_proba(S[va])
        + .1*general_temporal.predict_proba(T[va]),
        len(va), 6,
    )

    orientation = calibrated_neighbor(
        D_orientation,
        pair_tr, va,
        qmap, rmap, y, groups,
    )

    s = check(
        .75*stack + .25*orientation,
        len(va), 2,
    )

    return g, s


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()

    n = len(meta)

    assert n == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    print("=== ECHOGUARD V31 FINALIST CHALLENGE ===")

    banks = load_banks(
        OUTPUT, ids
    )

    X = banks["spectral"]
    S = banks["shape"]
    T = banks["temporal"]

    sequences = np.load(
        OUTPUT / "features_v10/train_sequences.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        sequences["sample_ids"], ids
    )

    Q = sequences["X"]

    assert Q.shape == (1331, 32, 19)

    assert np.array_equal(
        T, Q.reshape(n, -1)
    )

    query = np.arange(n)

    refs = np.flatnonzero(
        np.isin(y, PAIR)
    )

    assert len(refs) == 472

    qmap = np.arange(n)

    rmap = np.full(
        n, -1, dtype=int
    )

    rmap[refs] = np.arange(len(refs))

    views = motion_views(Q)

    distances = {}

    for name in [
        "original",
        "smooth",
        "derivative",
        "invariant",
    ]:

        print(
            "Building distance view:", name,
            flush=True,
        )

        _, matrix = build_matrices(
            views[name], query, refs
        )

        assert matrix.shape == (n, len(refs))
        assert np.isfinite(matrix).all()

        distances[name] = matrix

    D = distances["original"]

    multiscale = (
        .5*np.maximum(D, 0)
        + .3*np.maximum(distances["smooth"], 0)
        + .2*np.maximum(distances["derivative"], 0)
    )

    D_orientation = (
        .5*multiscale
        + .5*np.maximum(distances["invariant"], 0)
    )

    assert np.isfinite(D_orientation).all()

    # Verify V18 components on a historical fold
    # before beginning additional validation.

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        original["sample_ids"], ids
    )

    folds = original["folds"]

    tr = np.flatnonzero(folds != 1)
    va = np.flatnonzero(folds == 1)

    g, s = fit_reference(
        X, S, T, D, D_orientation,
        tr, va, qmap, rmap, y, groups,
    )

    old_general = np.load(
        OUTPUT / "benchmark_v13/probabilities_original.npz",
        allow_pickle=False,
    )

    old_specialist = np.load(
        OUTPUT / "benchmark_v18/probabilities_original.npz",
        allow_pickle=False,
    )

    for cache in [old_general, old_specialist]:

        assert np.array_equal(
            cache["sample_ids"], ids
        )

    expected_g = old_general["general_fused"][va]

    expected_s = old_specialist[
        "v18_orientation_hybrid"
    ][va]

    print(
        "General reconstruction difference:",
        np.max(np.abs(g-expected_g)),
    )

    print(
        "Specialist reconstruction difference:",
        np.max(np.abs(s-expected_s)),
    )

    assert np.allclose(
        g, expected_g,
        atol=1e-7, rtol=1e-6,
    )

    assert np.allclose(
        s, expected_s,
        atol=1e-7, rtol=1e-6,
    )

    assert np.array_equal(
        soft_hierarchy(g, s).argmax(axis=1),
        soft_hierarchy(
            expected_g, expected_s
        ).argmax(axis=1),
    )

    print("PASS: V18 component reconstruction")

    fold_rows = []
    summaries = []

    for protocol in ["fresh_a", "fresh_b"]:

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        historical = pd.read_csv(
            OUTPUT / "benchmark_v20"
            / f"oof_{protocol}.csv",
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

        folds = historical.fold.to_numpy()

        assert len(np.unique(folds)) == 5

        expected = historical.v18.to_numpy()

        outputs = {
            name: np.full((n, 6), np.nan)
            for name in FINALISTS
        }

        coverage = np.zeros(n, dtype=int)

        for fold in sorted(np.unique(folds)):

            fold_start = time.perf_counter()

            tr = np.flatnonzero(folds != fold)
            va = np.flatnonzero(folds == fold)

            assert not (
                set(groups[tr])
                & set(groups[va])
            )

            print(
                f"\nOuter fold: {fold}",
                flush=True,
            )

            print(
                "Reconstructing V18...",
                flush=True,
            )

            g, s = fit_reference(
                X, S, T, D, D_orientation,
                tr, va, qmap, rmap, y, groups,
            )

            rebuilt = LABELS[
                soft_hierarchy(g, s).argmax(axis=1)
            ]

            assert np.array_equal(
                rebuilt, expected[va]
            ), "V18 historical predictions differ"

            print(
                "PASS: V18 fresh fold reproduced",
                flush=True,
            )

            general, specialist = fit_v30(
                banks, tr, va, y, groups
            )

            result = candidates(
                g, s, general, specialist
            )

            for name in FINALISTS:

                p = check(
                    result[name], len(va), 6
                )

                outputs[name][va] = p

                pred = LABELS[
                    p.argmax(axis=1)
                ]

                score = macro(
                    y[va], pred
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                print(f"{name}: {score:.6f}")

            coverage[va] += 1

            print(
                "Fold seconds:",
                round(
                    time.perf_counter()-fold_start,
                    2,
                ),
                flush=True,
            )

        assert np.all(coverage == 1)

        frame = meta.copy()
        frame["fold"] = folds

        for name, p in outputs.items():

            check(p, n, 6)

            pred = LABELS[
                p.argmax(axis=1)
            ]

            frame[name] = pred

            scores = np.asarray([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ])

            summaries.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "pooled_f1": macro(y, pred),
                "worst_fold": scores.min(),
                "errors": int(np.sum(y != pred)),
                "pair_errors": int(np.sum(
                    ((y == 4) & (pred == 5))
                    | ((y == 5) & (pred == 4))
                )),
                "picking_recall": np.mean(
                    pred[y == 4] == 4
                ),
                "drinking_recall": np.mean(
                    pred[y == 5] == 5
                ),
                "fall_recall": np.mean(
                    pred[y == 6] == 6
                ),
                "false_falls": int(np.sum(
                    (y != 6) & (pred == 6)
                )),
                "corrected_vs_v18": int(np.sum(
                    (expected != y) & (pred == y)
                )),
                "new_errors_vs_v18": int(np.sum(
                    (expected == y) & (pred != y)
                )),
            })

        assert np.array_equal(
            frame.v18_control.to_numpy(),
            expected,
        )

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=LABELS,
            **outputs,
        )

        pd.DataFrame(summaries).to_csv(
            DEST / "model_comparison.csv",
            index=False,
        )

        pd.DataFrame(fold_rows).to_csv(
            DEST / "fold_metrics.csv",
            index=False,
        )

    summary = pd.DataFrame(summaries)

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["fresh_average"] = (
        ranking.fresh_a + ranking.fresh_b
    )/2

    ranking["gain_vs_v18_pp"] = 100*(
        ranking.fresh_average
        - ranking.loc[
            "v18_control", "fresh_average"
        ]
    )

    assert np.isclose(
        ranking.loc[
            "v18_control", "fresh_average"
        ],
        .939036,
        atol=1e-6,
        rtol=0,
    )

    ranking = ranking.sort_values(
        "fresh_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V31 FINALIST RANKING ===")
    print(ranking.to_string())

    print("\n=== V31 FULL COMPARISON ===")
    print(summary.to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("V18 reconstruction: PASS")
    print("Historical fresh predictions: EXACT")
    print("Additional grouped partitions: 2")
    print("Outer validation folds: 10")
    print("Outer subject overlap: 0")
    print("Meta-training: inner OOF only")
    print("Candidate weights: frozen")
    print("External data: No")
    print("Deep learning: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V31 finalist challenge completed.")


if __name__ == "__main__":
    main()
