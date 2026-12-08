"""EchoGuard V25: nested Macro F1 decision optimization."""

import time
import argparse
import numpy as np
import pandas as pd

from scipy.special import expit
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v8 import shape_svm
from src.benchmark_v10 import (
    build_matrices,
    calibrated_neighbor,
)
from src.benchmark_v13 import (
    full_stack,
    multiclass_svm,
    soft_hierarchy,
)
from src.benchmark_v18 import motion_views
from src.benchmark_v20 import fit_general

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v25"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 2040
INNER_FOLDS = 3
BIASES = (-0.4, -0.2, 0.0, 0.2, 0.4)

# Require at least 0.1 percentage points of
# inner improvement before changing the threshold.
MIN_GAIN = 0.001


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


def decision(p, bias):
    """Adjust only predictions within classes 4 and 5."""

    original = LABELS[np.argmax(p, axis=1)]
    pred = original.copy()

    gate = np.isin(original, PAIR)

    pair_mass = p[:, 3:5].sum(axis=1)

    picking_probability = np.divide(
        p[:, 3],
        pair_mass,
        out=np.full(len(p), 0.5),
        where=pair_mass > 0,
    )

    threshold = expit(-bias)

    pred[gate] = np.where(
        picking_probability[gate] >= threshold,
        4,
        5,
    )

    assert np.array_equal(
        pred[~gate], original[~gate]
    )

    assert np.array_equal(
        pred == 6, original == 6
    )

    if bias == 0:
        assert np.array_equal(pred, original)

    return pred


def fit_v18(
    X, S, T, D, D_orientation,
    tr, va, qmap, rmap, y, groups,
):
    """Reconstruct V18 on arbitrary disjoint subjects."""

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    assert set(y[tr]) == set(LABELS)

    pair_tr = tr[np.isin(y[tr], PAIR)]

    assert set(y[pair_tr]) == {4, 5}

    general = fit_general(
        X, y, tr, va
    )

    shape = shape_svm(
        S[pair_tr],
        y[pair_tr],
        groups[pair_tr],
    )

    p_shape = check(
        shape.predict_proba(S[va]),
        len(va), 2,
    )

    stack = check(
        full_stack(
            S, D, pair_tr, va,
            qmap, rmap, y, groups,
            p_shape,
        ),
        len(va), 2,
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

    fused_general = check(
        0.8 * general
        + 0.1 * shape_general.predict_proba(S[va])
        + 0.1 * temporal_general.predict_proba(T[va]),
        len(va), 6,
    )

    orientation = check(
        calibrated_neighbor(
            D_orientation,
            pair_tr, va,
            qmap, rmap, y, groups,
        ),
        len(va), 2,
    )

    specialist = check(
        0.75 * stack + 0.25 * orientation,
        len(va), 2,
    )

    return check(
        soft_hierarchy(
            fused_general, specialist
        ),
        len(va), 6,
    )


def select_bias(p, y):
    """Choose the threshold using inner predictions only."""

    scores = {
        bias: macro(y, decision(p, bias))
        for bias in BIASES
    }

    # Prefer smaller adjustments when scores tie.
    best = max(
        BIASES,
        key=lambda bias: (
            scores[bias],
            -abs(bias),
        ),
    )

    gain = scores[best] - scores[0.0]

    if gain < MIN_GAIN:
        best = 0.0

    return best, scores


def metrics(y, pred, reference):
    cm = confusion_matrix(
        y, pred, labels=LABELS
    )

    errors = int(np.sum(y != pred))

    return {
        "pooled_f1": macro(y, pred),
        "total_errors": errors,
        "pair_errors": int(cm[3, 4] + cm[4, 3]),
        "picking_to_drinking": int(cm[3, 4]),
        "drinking_to_picking": int(cm[4, 3]),
        "picking_recall": cm[3, 3]/cm[3].sum(),
        "drinking_recall": cm[4, 4]/cm[4].sum(),
        "fall_recall": cm[5, 5]/cm[5].sum(),
        "false_falls": int(np.sum(
            (y != 6) & (pred == 6)
        )),
        "corrected_vs_v18": int(np.sum(
            (reference != y) & (pred == y)
        )),
        "new_errors_vs_v18": int(np.sum(
            (reference == y) & (pred != y)
        )),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=[
            "original",
            "alternative",
            "unseen_site",
        ],
        default=["original", "alternative"],
    )

    args = parser.parse_args()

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

    def load_cache(path):
        cache = np.load(
            OUTPUT / path,
            allow_pickle=False,
        )
        assert np.array_equal(
            ids, cache["sample_ids"]
        )
        return cache

    baseline = load_cache(
        "validation_v1/baseline_train_features.npz"
    )["X"]

    V2 = load_cache(
        "features_v2/train_features.npz"
    )["X"]

    V3 = load_cache(
        "features_v3/train_features.npz"
    )["X"]

    S = load_cache(
        "features_v8/train_features.npz"
    )["X"]

    sequences = load_cache(
        "features_v10/train_sequences.npz"
    )["X"]

    X = np.column_stack([baseline, V2, V3])
    T = sequences.reshape(len(y), -1)

    assert X.shape == (1331, 766)
    assert S.shape == (1331, 992)
    assert T.shape == (1331, 608)

    for matrix in [X, S, T]:
        assert np.isfinite(matrix).all()

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(original["labels"], y)

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv"
    ).set_index("sample_id").loc[meta.sample_id]

    for col in ["label", "subject_id", "site"]:
        assert np.array_equal(
            alternative[col].to_numpy(),
            meta[col].to_numpy(),
        )

    protocols = {}

    for name, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:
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

        protocols["unseen_site"].append(
            (str(site), tr, va)
        )

    refs = np.flatnonzero(
        np.isin(y, PAIR)
    )

    qmap = np.arange(len(y))

    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    assert len(refs) == 472

    print("=== ECHOGUARD V25 DECISION OPTIMIZATION ===")
    print("Protocols:", args.protocols)
    print("Inner folds:", INNER_FOLDS)
    print("Candidate biases:", BIASES)

    views = motion_views(sequences)

    distances = {}

    for name in [
        "original", "smooth",
        "derivative", "invariant",
    ]:

        print(
            f"Computing {name} distances...",
            flush=True,
        )

        _, d = build_matrices(
            views[name], qmap, refs
        )

        assert d.shape == (len(y), len(refs))
        assert np.isfinite(d).all()

        distances[name] = d

    D = distances["original"]

    multiscale = (
        0.50 * np.maximum(D, 0)
        + 0.30 * np.maximum(distances["smooth"], 0)
        + 0.20 * np.maximum(distances["derivative"], 0)
    )

    D_orientation = (
        0.50 * multiscale
        + 0.50 * np.maximum(distances["invariant"], 0)
    )

    def fit(tr, va):
        return fit_v18(
            X, S, T, D, D_orientation,
            tr, va, qmap, rmap, y, groups,
        )

    # Verify reconstructed probabilities against
    # the existing V18 predictions.
    print("\n=== HISTORICAL REGRESSION TEST ===")

    tr, va = protocols["original"][0][1:]

    rebuilt = fit(tr, va)

    cached13 = load_cache(
        "benchmark_v13/probabilities_original.npz"
    )

    cached18 = load_cache(
        "benchmark_v18/probabilities_original.npz"
    )

    expected = soft_hierarchy(
        cached13["general_fused"][va],
        cached18["v18_orientation_hybrid"][va],
    )

    delta = np.max(np.abs(rebuilt - expected))

    print("Maximum probability difference:", delta)

    assert np.allclose(
        rebuilt, expected,
        atol=2e-5, rtol=1e-5,
    )

    assert np.array_equal(
        decision(rebuilt, 0.0),
        decision(expected, 0.0),
    )

    print("PASS: V18 reconstruction verified.")

    summaries = []
    all_choices = []

    for protocol in args.protocols:

        print(f"\n=== PROTOCOL: {protocol} ===")

        v13 = load_cache(
            f"benchmark_v13/probabilities_{protocol}.npz"
        )

        v18 = load_cache(
            f"benchmark_v18/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            v13["general_classes"], LABELS
        )

        assert np.array_equal(
            v13["specialist_classes"], PAIR
        )

        assert np.array_equal(
            v18["classes"], PAIR
        )

        outer_p = check(
            soft_hierarchy(
                v13["general_fused"],
                v18["v18_orientation_hybrid"],
            ),
            len(y), 6,
        )

        reference = decision(outer_p, 0.0)

        historical = pd.read_csv(
            OUTPUT / "benchmark_v18"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        for col in ["label", "subject_id", "site"]:
            assert np.array_equal(
                historical[col].to_numpy(),
                meta[col].to_numpy(),
            )

        assert np.array_equal(
            reference,
            historical.v18_orientation_hybrid.to_numpy(),
        )

        tuned = np.full(len(y), -1, dtype=int)
        applied_bias = np.full(len(y), np.nan)

        coverage = np.zeros(len(y), dtype=int)
        fold_rows = []
        choices = []

        for fold, tr, va in protocols[protocol]:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            print(
                f"\nOuter fold/site: {fold}",
                flush=True,
            )

            cv = GroupKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=SEED,
            )

            inner_p = np.full(
                (len(tr), 6), np.nan
            )

            inner_coverage = np.zeros(
                len(tr), dtype=int
            )

            for number, (it, iv) in enumerate(
                cv.split(X[tr], y[tr], groups[tr]),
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
                    f"  Inner fold {number}/{INNER_FOLDS}",
                    flush=True,
                )

                inner_p[iv] = fit(
                    inner_tr, inner_va
                )

                inner_coverage[iv] += 1

            assert np.all(inner_coverage == 1)
            check(inner_p, len(tr), 6)

            # Outer labels are not used here.
            bias, scores = select_bias(
                inner_p, y[tr]
            )

            threshold = float(expit(-bias))

            tuned[va] = decision(
                outer_p[va], bias
            )

            applied_bias[va] = bias
            coverage[va] += 1

            observed = np.unique(y[va])

            old_score = macro(
                y[va], reference[va], observed
            )

            new_score = macro(
                y[va], tuned[va], observed
            )

            choice = {
                "protocol": protocol,
                "fold": fold,
                "selected_bias": bias,
                "picking_threshold": threshold,
                "inner_reference_f1": scores[0.0],
                "inner_selected_f1": scores[bias],
                **{
                    f"inner_bias_{b:+.1f}": s
                    for b, s in scores.items()
                },
            }

            choices.append(choice)
            all_choices.append(choice)

            fold_rows.append({
                "protocol": protocol,
                "fold": fold,
                "v18_f1": old_score,
                "v25_f1": new_score,
                "gain_pp": 100*(new_score-old_score),
            })

            print("  Inner scores:", scores)
            print("  Selected bias:", bias)
            print("  Picking threshold:", threshold)
            print(f"  V18 F1: {old_score:.6f}")
            print(f"  V25 F1: {new_score:.6f}")

            print(
                f"  Fold duration: "
                f"{time.perf_counter()-fold_start:.2f}s",
                flush=True,
            )

        assert np.all(coverage == 1)
        assert np.isfinite(applied_bias).all()

        assert np.array_equal(
            tuned == 6, reference == 6
        )

        non_pair = ~np.isin(reference, PAIR)

        assert np.array_equal(
            tuned[non_pair], reference[non_pair]
        )

        frame = meta.copy()

        frame["v18"] = reference
        frame["v25"] = tuned
        frame["selected_bias"] = applied_bias

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        folds = pd.DataFrame(fold_rows)

        folds.to_csv(
            DEST / f"fold_metrics_{protocol}.csv",
            index=False,
        )

        pd.DataFrame(choices).to_csv(
            DEST / f"selected_biases_{protocol}.csv",
            index=False,
        )

        rows = []

        for name, pred in [
            ("v18", reference),
            ("v25", tuned),
        ]:

            score = folds[f"{name}_f1"]

            row = {
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": score.mean(),
                "std": score.std(ddof=1),
                "worst_fold": score.min(),
                **metrics(y, pred, reference),
            }

            rows.append(row)
            summaries.append(row)

        pd.DataFrame(rows).to_csv(
            DEST / f"model_comparison_{protocol}.csv",
            index=False,
        )

    summary = pd.DataFrame(summaries)
    choices = pd.DataFrame(all_choices)

    print("\n=== V25 SELECTED THRESHOLDS ===")

    print(
        choices[
            [
                "protocol",
                "fold",
                "selected_bias",
                "picking_threshold",
                "inner_reference_f1",
                "inner_selected_f1",
            ]
        ].to_string(index=False)
    )

    print("\n=== V25 ROBUSTNESS COMPARISON ===")
    print(summary.to_string(index=False))

    if {"original", "alternative"}.issubset(
        set(args.protocols)
    ):

        grouped = summary[
            summary.protocol.isin(
                ["original", "alternative"]
            )
        ].groupby("model").mean_macro_f1.mean()

        print("\n=== V25 GROUPED RANKING ===")
        print(grouped.sort_values(
            ascending=False
        ).to_string())

        print(
            "V25 gain over V18 (pp):",
            100*(grouped["v25"]-grouped["v18"]),
        )

    print("\n=== FINAL VERIFICATION ===")
    print("Historical V18 reconstruction: PASS")
    print("Threshold selection: inner grouped predictions")
    print("Outer subject leakage: 0")
    print("Non-pair predictions changed: 0")
    print("Fall predictions changed: 0")
    print("Fresh validation caches accessed: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V25 decision optimization completed.")


if __name__ == "__main__":
    main()
