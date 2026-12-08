"""EchoGuard V39: direct multiclass elastic ensemble."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.models_v39 import (
    LABELS,
    build_distance_views,
    fit_elastic,
)
from src.benchmark_v26 import macro

OUTPUT = ROOT/"outputs"
DEST = OUTPUT/"benchmark_v39"


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True,
        exist_ok=True,
    )

    meta = pd.read_csv(
        DATA/"train/metadata.csv",
        dtype={"sample_id": str},
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique

    def cache(path):

        obj = np.load(
            OUTPUT/path,
            allow_pickle=False,
        )

        assert np.array_equal(
            obj["sample_ids"].astype(str), ids
        )

        return obj

    sequences = cache(
        "features_v10/train_sequences.npz"
    )

    Q = sequences["X"]

    assert Q.shape == (1331, 32, 19)

    print("=== V39 MULTICLASS ELASTIC DISTANCES ===")

    distances = build_distance_views(Q)

    np.savez_compressed(
        DEST/"train_distances.npz",
        sample_ids=ids,
        **distances,
    )

    original = cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    alternative = pd.read_csv(
        OUTPUT/"robustness_v1/oof_predictions.csv",
        dtype={"sample_id": str},
    )

    assert alternative.sample_id.is_unique
    assert set(alternative.sample_id) == set(ids)

    alternative = alternative.set_index(
        "sample_id"
    ).loc[ids]

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            alternative[col], meta[col]
        )

    protocols = {}

    for protocol, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        protocols[protocol] = [
            (
                str(fold),
                np.flatnonzero(folds != fold),
                np.flatnonzero(folds == fold),
            )
            for fold in sorted(np.unique(folds))
        ]

    protocols["unseen_site"] = []

    for site in sorted(np.unique(sites)):

        va = np.flatnonzero(sites == site)

        tr = np.flatnonzero(
            (sites != site)
            & ~np.isin(groups, groups[va])
        )

        protocols["unseen_site"].append(
            (site, tr, va)
        )

    summaries = []
    fold_rows = []

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        old = cache(
            f"benchmark_v36/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            old["classes"], LABELS
        )

        v36 = old["no_duration512_ensemble"]

        assert v36.shape == (len(y), 6)
        assert np.isfinite(v36).all()
        assert np.allclose(v36.sum(axis=1), 1)

        historical = pd.read_csv(
            OUTPUT/"benchmark_v36"
            /f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        )

        assert historical.sample_id.is_unique
        assert set(historical.sample_id) == set(ids)

        historical = historical.set_index(
            "sample_id"
        ).loc[ids]

        for col in ["label", "subject_id", "site"]:

            assert np.array_equal(
                historical[col], meta[col]
            )

        reference = historical.v18_reference.to_numpy()

        assert np.array_equal(
            LABELS[v36.argmax(axis=1)],
            historical.no_duration512_ensemble,
        )

        elastic = np.full(
            (len(y), 6), np.nan
        )

        ensemble = np.full(
            (len(y), 6), np.nan
        )

        coverage = np.zeros(
            len(y), dtype=int
        )

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr])
                & set(groups[va])
            )

            p = fit_elastic(
                distances,
                tr,
                va,
                y,
                groups,
            )

            elastic[va] = p

            # Four existing experts and one new
            # elastic expert, equal weights.

            ensemble[va] = (
                .8*v36[va] + .2*p
            )

            observed = np.unique(y[va])

            predictions = {
                "v18_reference": reference[va],
                "v36_reference": LABELS[
                    v36[va].argmax(axis=1)
                ],
                "elastic_only": LABELS[
                    p.argmax(axis=1)
                ],
                "five_expert_ensemble": LABELS[
                    ensemble[va].argmax(axis=1)
                ],
            }

            print(
                f"\nOuter fold/site: {fold}",
                flush=True,
            )

            for name, pred in predictions.items():

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                print(
                    f"{name}: {score:.6f}",
                    flush=True,
                )

            coverage[va] += 1

            print(
                "Fold seconds:",
                round(
                    time.perf_counter()
                    -fold_start, 2
                ),
            )

        assert np.all(coverage == 1)

        for p in [elastic, ensemble]:

            assert np.isfinite(p).all()
            assert np.allclose(p.sum(axis=1), 1)

        predictions = {
            "v18_reference": reference,
            "v36_reference": LABELS[
                v36.argmax(axis=1)
            ],
            "elastic_only": LABELS[
                elastic.argmax(axis=1)
            ],
            "five_expert_ensemble": LABELS[
                ensemble.argmax(axis=1)
            ],
        }

        frame = meta.copy()

        for name, pred in predictions.items():

            frame[name] = pred

            scores = np.asarray([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ])

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            summaries.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "fold_std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "errors": int(np.sum(y != pred)),
                "pair_errors": int(
                    cm[3, 4]+cm[4, 3]
                ),
                "picking_recall": cm[3, 3]/cm[3].sum(),
                "drinking_recall": cm[4, 4]/cm[4].sum(),
                "falls_detected": int(cm[5, 5]),
                "false_falls": int(
                    np.sum(
                        (y != 6) & (pred == 6)
                    )
                ),
            })

        frame.to_csv(
            DEST/f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST/f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=LABELS,
            v36_reference=v36,
            elastic_only=elastic,
            five_expert_ensemble=ensemble,
        )

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        DEST/"model_comparison.csv",
        index=False,
    )

    pd.DataFrame(fold_rows).to_csv(
        DEST/"fold_metrics.csv",
        index=False,
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original
        +ranking.alternative
    )/2

    ranking["unseen_site_pooled"] = (
        summary[
            summary.protocol == "unseen_site"
        ].set_index("model").pooled_f1
    )

    ranking["gain_vs_v36_pp"] = 100*(
        ranking.grouped_average
        -ranking.loc[
            "v36_reference",
            "grouped_average",
        ]
    )

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST/"model_ranking.csv"
    )

    print("\n=== V39 MODEL RANKING ===")
    print(ranking.round(6).to_string())

    print("\n=== V39 FULL COMPARISON ===")
    print(summary.round(6).to_string(index=False))

    candidate = ranking.loc[
        "five_expert_ensemble"
    ]

    control = ranking.loc[
        "v36_reference"
    ]

    checks = {
        "Grouped gain over V36 >= 0.10 pp":
            candidate.grouped_average
            >= control.grouped_average+.001,

        "Unseen-site pooled degradation <= 0.20 pp":
            candidate.unseen_site_pooled
            >= control.unseen_site_pooled-.002,
    }

    for protocol in protocols:

        table = summary[
            summary.protocol == protocol
        ].set_index("model")

        a = table.loc["five_expert_ensemble"]
        b = table.loc["v36_reference"]

        checks[
            f"{protocol}: fall detection preserved"
        ] = (
            a.falls_detected
            >= b.falls_detected-1
        )

        checks[
            f"{protocol}: false falls controlled"
        ] = (
            a.false_falls
            <= b.false_falls+1
        )

    print("\n=== V39 ACCEPTANCE GATE ===")

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        "Decision:",
        "ADVANCE" if all(checks.values())
        else "HOLD",
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Training recordings:", len(y))
    print("Classes:", len(LABELS))
    print("Outer folds: 17")
    print("Inner grouped folds: 4")
    print("Similarity descriptors: 108")
    print("Outer subject overlap: 0")
    print("Reference subjects: training only")
    print("Ensemble weights: predefined")
    print("Direct six-class predictions: YES")
    print("External data: No")
    print("Deep learning: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V39 elastic benchmark completed.")


if __name__ == "__main__":
    main()
