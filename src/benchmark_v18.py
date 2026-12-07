"""EchoGuard V18: multiresolution elastic motion matching."""

import time
import numpy as np
import pandas as pd

from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v10 import (
    build_matrices,
    calibrated_neighbor,
)
from src.benchmark_v13 import soft_hierarchy

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v18"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])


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


def motion_views(X):
    """Recording-local temporal transformations."""

    assert X.shape[1:] == (32, 19)

    # Coarse temporal morphology.
    smooth = gaussian_filter1d(
        X,
        sigma=1.5,
        axis=1,
        mode="nearest",
    )

    # Temporal derivatives in normalized time.
    # Fixed amplification preserves useful differences.
    derivative = 3.0 * np.gradient(
        smooth, axis=1
    )

    # Fold the 16 signed velocity bands into
    # eight direction-invariant spectral bands.
    invariant = X.copy()

    negative = X[:, :, :8][:, :, ::-1]
    positive = X[:, :, 8:16]

    folded = np.sqrt(
        (negative ** 2 + positive ** 2) / 2
    )

    invariant[:, :, :8] = folded[:, :, ::-1]
    invariant[:, :, 8:16] = folded

    # Channel 16: energy
    # Channel 17: signed velocity centroid
    # Channel 18: absolute velocity centroid
    invariant[:, :, 17] = np.abs(
        invariant[:, :, 17]
    )

    # Check preservation of spectral squared norm.
    assert np.allclose(
        np.sum(X[:, :, :16] ** 2, axis=2),
        np.sum(
            invariant[:, :, :16] ** 2,
            axis=2,
        ),
        atol=1e-6,
    )

    views = {
        "original": X,
        "smooth": smooth,
        "derivative": derivative,
        "invariant": invariant,
    }

    for name, values in views.items():
        assert values.shape == X.shape
        assert np.isfinite(values).all()

        views[name] = np.ascontiguousarray(
            values, dtype=np.float32
        )

    return views


def predict(general, specialist):
    return LABELS[np.argmax(
        soft_hierarchy(general, specialist),
        axis=1,
    )]


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique

    def load_cache(relative):
        cache = np.load(
            OUTPUT / relative,
            allow_pickle=False,
        )
        assert np.array_equal(
            cache["sample_ids"], ids
        )
        return cache

    X = load_cache(
        "features_v10/train_sequences.npz"
    )["X"]

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert X.shape == (1331, 32, 19)
    assert np.array_equal(original["labels"], y)

    pair_mask = np.isin(y, PAIR)
    refs = np.flatnonzero(pair_mask)
    query = np.arange(len(y))

    assert len(refs) == 472

    qmap = query.copy()

    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    views = motion_views(X)

    print("=== ECHOGUARD V18 MULTIRESOLUTION DTW ===")
    print("Temporal views:", list(views))

    distances = {}

    for name, values in views.items():

        print(
            f"\nComputing {name} distances...",
            flush=True,
        )

        _, D = build_matrices(
            values, query, refs
        )

        assert D.shape == (len(y), len(refs))
        assert np.isfinite(D).all()

        distances[name] = np.maximum(D, 0)

    # Predetermined mixtures of elastic distances.
    # No fitted scaling across validation subjects.
    distances["multiscale"] = (
        0.50 * distances["original"]
        + 0.30 * distances["smooth"]
        + 0.20 * distances["derivative"]
    )

    distances["orientation_robust"] = (
        0.50 * distances["multiscale"]
        + 0.50 * distances["invariant"]
    )

    experts = [
        "original",
        "smooth",
        "derivative",
        "invariant",
        "multiscale",
        "orientation_robust",
    ]

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv"
    ).set_index("sample_id").loc[meta.sample_id]

    assert np.array_equal(
        alternative.label.to_numpy(), y
    )
    assert np.array_equal(
        alternative.subject_id.to_numpy(), groups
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
        "v17_control",
        "v18_original_neighbor",
        "v18_multiscale",
        "v18_orientation_robust",
        "v18_multiscale_hybrid",
        "v18_orientation_hybrid",
        "v18_temporal_ensemble",
    ]

    fold_rows = []
    binary_rows = []
    summary_rows = []

    for protocol, splits in protocols.items():

        print(f"\n=== PROTOCOL: {protocol} ===")

        v13 = load_cache(
            f"benchmark_v13/probabilities_{protocol}.npz"
        )

        v17 = load_cache(
            f"benchmark_v17/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            v13["general_classes"], LABELS
        )
        assert np.array_equal(
            v13["specialist_classes"], PAIR
        )
        assert np.array_equal(
            v17["classes"], PAIR
        )

        general = check(
            v13["general_fused"], len(y), 6
        )

        stack = check(
            v13["specialist_all"], len(y), 2
        )

        tuned = check(
            v17["v17_hybrid_25"], len(y), 2
        )

        ref13 = pd.read_csv(
            OUTPUT / "benchmark_v13"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        ref17 = pd.read_csv(
            OUTPUT / "benchmark_v17"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        for frame in [ref13, ref17]:
            for col in ["label", "subject_id", "site"]:
                assert np.array_equal(
                    frame[col].to_numpy(),
                    meta[col].to_numpy(),
                )

        old = ref13.v13_full_soft.to_numpy()

        assert np.array_equal(
            predict(general, stack), old
        )
        assert np.array_equal(
            predict(general, tuned),
            ref17.v17_hybrid_25.to_numpy(),
        )

        outputs = {
            name: np.full((len(y), 2), np.nan)
            for name in names
        }

        outputs["v13_control"] = stack.copy()
        outputs["v17_control"] = tuned.copy()

        expert_oof = {
            name: np.full((len(y), 2), np.nan)
            for name in experts
        }

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            assert set(y[pair_tr]) == {4, 5}

            print(f"\nFold/site: {fold}", flush=True)

            probs = {}

            for name in experts:

                probs[name] = check(
                    calibrated_neighbor(
                        distances[name],
                        pair_tr, va,
                        qmap, rmap, y, groups,
                    ),
                    len(va), 2,
                )

                expert_oof[name][va] = probs[name]

                binary = pair_mask[va]

                binary_pred = PAIR[np.argmax(
                    probs[name][binary], axis=1
                )]

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "expert": name,
                    "binary_f1": macro(
                        y[va][binary],
                        binary_pred,
                        PAIR,
                    ),
                })

            multiscale = probs["multiscale"]
            robust = probs["orientation_robust"]

            outputs["v18_original_neighbor"][va] = (
                probs["original"]
            )

            outputs["v18_multiscale"][va] = multiscale

            outputs["v18_orientation_robust"][va] = robust

            outputs["v18_multiscale_hybrid"][va] = (
                0.75 * stack[va]
                + 0.25 * multiscale
            )

            outputs["v18_orientation_hybrid"][va] = (
                0.75 * stack[va]
                + 0.25 * robust
            )

            temporal_ensemble = (
                probs["original"]
                + multiscale
                + robust
            ) / 3

            outputs["v18_temporal_ensemble"][va] = (
                0.50 * stack[va]
                + 0.50 * temporal_ensemble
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

        for p in expert_oof.values():
            check(p, len(y), 2)

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=PAIR,
            **outputs,
            **expert_oof,
        )

    details = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows)
    binary = pd.DataFrame(binary_rows)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    binary.to_csv(
        DEST / "binary_metrics.csv", index=False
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

    ranking.to_csv(DEST / "model_ranking.csv")

    print("\n=== V18 TEMPORAL DIAGNOSTICS ===")

    print(
        binary.groupby(["expert", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V18 MODEL RANKING ===")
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
    print("V13 and V17 controls reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Neighbor calibration: grouped inner folds")
    print("Temporal transforms: recording-local")
    print("Test data accessed: No")

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V18 multiresolution benchmark completed.")


if __name__ == "__main__":
    main()
