"""EchoGuard V10: full six-class robustness evaluation."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA

from src.benchmark_v4 import (
    extra_trees, catboost, lightgbm,
)

from src.benchmark_v7 import refine

from src.benchmark_v10 import (
    build_matrices,
    calibrated_neighbor,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "robustness_v10"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])


def macro(y, pred, labels=LABELS):
    return f1_score(
        y, pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    paths = [
        "validation_v1/baseline_train_features.npz",
        "features_v2/train_features.npz",
        "features_v3/train_features.npz",
        "features_v10/train_sequences.npz",
    ]

    caches = [
        np.load(OUTPUT / p, allow_pickle=False)
        for p in paths
    ]

    for cache in caches:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.isfinite(cache["X"]).all()

    assert np.array_equal(y, caches[0]["y"])

    X = np.column_stack([
        cache["X"] for cache in caches[:3]
    ])

    sequences = caches[3]["X"]

    assert X.shape == (1331, 766)
    assert sequences.shape == (1331, 32, 19)

    pair_mask = np.isin(y, PAIR)
    refs = np.flatnonzero(pair_mask)

    assert len(refs) == 472

    # Include all training recordings as potential
    # inference queries, since gates differ by protocol.
    query = np.arange(len(y))

    qmap = query.copy()

    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    print("=== ECHOGUARD V10 ROBUSTNESS ===")
    print("Training recordings:", len(y))
    print("Independent subjects:", len(set(groups)))
    print("Reference recordings:", len(refs))
    print("Configuration: FROZEN")

    _, D = build_matrices(sequences, query, refs)

    assert D.shape == (1331, 472)
    assert np.isfinite(D).all()

    original_cache = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        ids, original_cache["sample_ids"]
    )
    assert np.array_equal(
        y, original_cache["labels"]
    )
    assert np.array_equal(
        LABELS, original_cache["classes"]
    )

    sources = {
        "original": (
            "benchmark_v8/oof_predictions.csv",
            "shape_svm",
        ),
        "alternative": (
            "robustness_v1/oof_predictions.csv",
            "v8",
        ),
        "unseen_site": (
            "site_robustness_v1/oof_predictions.csv",
            "v8",
        ),
    }

    results = []
    summaries = []

    for protocol, (path, column) in sources.items():

        previous = pd.read_csv(OUTPUT / path)

        assert previous.sample_id.is_unique
        assert set(previous.sample_id) == set(meta.sample_id)

        previous = (
            previous.set_index("sample_id")
            .loc[meta.sample_id]
            .reset_index()
        )

        for field in ["label", "subject_id", "site"]:
            assert np.array_equal(
                previous[field].to_numpy(),
                meta[field].to_numpy(),
            )

        reference = previous[column].to_numpy()

        old_cache = np.load(
            OUTPUT / "benchmark_v9"
            / f"oof_{protocol}.npz",
            allow_pickle=False,
        )

        assert np.array_equal(
            ids, old_cache["sample_ids"]
        )

        assert np.array_equal(
            old_cache["classes"], PAIR
        )

        old = old_cache["v8_control"]

        assert old.shape == (1331, 2)
        assert np.isfinite(old).all()
        assert np.allclose(old.sum(axis=1), 1)

        if protocol == "unseen_site":

            splits = []

            for site in sorted(set(sites)):
                va = np.flatnonzero(sites == site)

                tr = np.flatnonzero(
                    (sites != site)
                    & ~np.isin(groups, groups[va])
                )

                assert site not in set(sites[tr])

                splits.append((site, tr, va))

        else:

            folds = previous.fold.to_numpy()

            assert set(folds) == set(range(1, 6))

            if protocol == "original":
                assert np.array_equal(
                    folds, original_cache["folds"]
                )

            splits = [
                (
                    str(f),
                    np.flatnonzero(folds != f),
                    np.flatnonzero(folds == f),
                )
                for f in range(1, 6)
            ]

        v8_oof = np.full(len(y), -1, dtype=int)
        v10_oof = np.full(len(y), -1, dtype=int)

        general_oof = np.full((len(y), 6), np.nan)
        hybrid_oof = old.copy()

        coverage = np.zeros(len(y), dtype=int)

        print(f"\n=== PROTOCOL: {protocol} ===", flush=True)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[tr]) == set(LABELS)

            print(f"\nFold/site: {fold}", flush=True)

            if protocol == "original":

                general = original_cache[
                    "equal_weight_ensemble"
                ][va]

            else:

                probabilities = []

                factories = {
                    "Extra Trees": extra_trees,
                    "CatBoost": lambda: catboost(5),
                    "LightGBM": lightgbm,
                }

                for name, factory in factories.items():

                    print(f"Training {name}...", flush=True)

                    model = factory()
                    model.fit(X[tr], y[tr])

                    assert np.array_equal(
                        model.classes_, LABELS
                    )

                    probabilities.append(
                        model.predict_proba(X[va])
                    )

                general = np.mean(
                    probabilities, axis=0
                )

            assert np.isfinite(general).all()
            assert np.allclose(general.sum(axis=1), 1)

            v8_pred = refine(
                general, old[va], weight=0.5
            )

            assert np.array_equal(
                v8_pred, reference[va]
            ), f"V8 reproduction failed: {protocol}/{fold}"

            # Only use the general classifier's
            # predicted classes to decide eligibility.
            gate = np.isin(
                LABELS[np.argmax(general, axis=1)],
                PAIR,
            )

            eligible = va[gate]
            pair_tr = tr[pair_mask[tr]]

            assert set(y[pair_tr]) == {4, 5}

            hybrid = old[va].copy()

            if len(eligible):

                p_dtw = calibrated_neighbor(
                    D,
                    pair_tr,
                    eligible,
                    qmap,
                    rmap,
                    y,
                    groups,
                )

                assert p_dtw.shape == (len(eligible), 2)

                hybrid[gate] = (
                    old[eligible] + p_dtw
                ) / 2

            v10_pred = refine(
                general, hybrid, weight=0.5
            )

            assert np.array_equal(
                v10_pred[~gate], v8_pred[~gate]
            )

            v8_oof[va] = v8_pred
            v10_oof[va] = v10_pred

            general_oof[va] = general
            hybrid_oof[va] = hybrid

            coverage[va] += 1

            observed = np.unique(y[va])

            for name, pred in [
                ("v8", v8_pred),
                ("v10", v10_pred),
            ]:

                score = macro(y[va], pred, observed)

                results.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": float(score),
                    "samples": len(va),
                })

                print(f"{name}: F1={score:.6f}")

            print("Eligible predictions:", len(eligible))

        assert np.all(coverage == 1)
        assert np.array_equal(v8_oof, reference)
        assert np.isfinite(general_oof).all()

        assert set(v10_oof).issubset(set(LABELS))

        frame = meta.copy()
        frame["v8"] = v8_oof
        frame["v10"] = v10_oof

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            general_classes=LABELS,
            specialist_classes=PAIR,
            general=general_oof,
            v8_specialist=old,
            v10_specialist=hybrid_oof,
        )

        for name, pred in [
            ("v8", v8_oof),
            ("v10", v10_oof),
        ]:

            scores = np.array([
                r["macro_f1"]
                for r in results
                if r["protocol"] == protocol
                and r["model"] == name
            ])

            cm = confusion_matrix(y, pred, labels=LABELS)

            per_class = f1_score(
                y, pred,
                labels=LABELS,
                average=None,
                zero_division=0,
            )

            summaries.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": float(scores.mean()),
                "std": float(scores.std(ddof=1)),
                "worst_fold": float(scores.min()),
                "pooled_f1": float(macro(y, pred)),
                "picking_f1": float(per_class[3]),
                "drinking_f1": float(per_class[4]),
                "pair_errors": int(cm[3, 4] + cm[4, 3]),
                "total_errors": int(np.sum(y != pred)),
                "fall_recall": float(cm[5, 5] / cm[5].sum()),
            })

    details = pd.DataFrame(results)
    summary = pd.DataFrame(summaries)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    # Confirm our previous development results.
    original_v10 = summary.loc[
        (summary.protocol == "original")
        & (summary.model == "v10"),
        "mean_macro_f1",
    ].iloc[0]

    assert abs(original_v10 - 0.943569) < 1e-5

    print("\n=== FULL ROBUSTNESS COMPARISON ===")
    print(summary.to_string(index=False))

    print("\n=== UNSEEN-SITE COMPARISON ===")

    comparison = details[
        details.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    comparison["v10_gain"] = (
        comparison["v10"] - comparison["v8"]
    )

    print(comparison.to_string())

    comparison.to_csv(
        DEST / "site_comparison.csv"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("V8 reference reproduced across all protocols: YES")
    print("Original V10 benchmark reproduced: YES")
    print("Configuration changed: NO")
    print("Subject leakage: 0")
    print("Test data accessed: No")
    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("PASS: V10 full robustness evaluation completed.")


if __name__ == "__main__":
    main()
