"""EchoGuard V40: frozen five-expert finalist assessment."""

import time
import numpy as np
import pandas as pd

from src.features_v2 import ROOT, DATA
from src.models_v39 import LABELS, fit_elastic
from src.benchmark_v37 import metrics
from src.benchmark_v26 import macro

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v40"


def check(p, n):

    assert p.shape == (n, 6)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def main():

    start = time.perf_counter()

    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        DATA / "train/metadata.csv",
        dtype={"sample_id": str},
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    def cache(path):

        obj = np.load(
            OUTPUT / path,
            allow_pickle=False,
        )

        assert np.array_equal(
            obj["sample_ids"].astype(str),
            ids,
        )

        return obj

    distance_cache = cache(
        "benchmark_v39/train_distances.npz"
    )

    distances = {
        name: distance_cache[name]
        for name in [
            "original",
            "multiscale",
            "orientation",
        ]
    }

    for D in distances.values():

        assert D.shape == (1331, 1331)
        assert np.isfinite(D).all()
        assert np.all(D >= 0)

    print("=== V39 HISTORICAL RECONSTRUCTION ===")

    original = cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    historical = cache(
        "benchmark_v39/probabilities_original.npz"
    )

    assert np.array_equal(
        historical["classes"], LABELS
    )

    for fold in sorted(
        np.unique(original["folds"])
    ):

        tr = np.flatnonzero(
            original["folds"] != fold
        )

        va = np.flatnonzero(
            original["folds"] == fold
        )

        p = fit_elastic(
            distances, tr, va, y, groups
        )

        expected = historical[
            "elastic_only"
        ][va]

        assert np.allclose(
            p, expected,
            atol=1e-7,
            rtol=1e-6,
        )

        combined = (
            .8*historical["v36_reference"][va]
            + .2*p
        )

        expected_combined = historical[
            "five_expert_ensemble"
        ][va]

        assert np.allclose(
            combined,
            expected_combined,
            atol=1e-7,
            rtol=1e-6,
        )

        assert np.array_equal(
            combined.argmax(axis=1),
            expected_combined.argmax(axis=1),
        )

        print(
            f"Fold {fold}: PASS, "
            f"max difference="
            f"{np.max(np.abs(combined-expected_combined))}"
        )

    summaries = []
    fold_rows = []

    for protocol in ["fresh_a", "fresh_b"]:

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        reference_frame = pd.read_csv(
            OUTPUT / "benchmark_v20"
            / f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        )

        v37_frame = pd.read_csv(
            OUTPUT / "benchmark_v37"
            / f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        )

        for frame in [
            reference_frame,
            v37_frame,
        ]:

            assert frame.sample_id.is_unique
            assert set(frame.sample_id) == set(ids)

        reference_frame = reference_frame.set_index(
            "sample_id"
        ).loc[ids]

        v37_frame = v37_frame.set_index(
            "sample_id"
        ).loc[ids]

        for frame in [
            reference_frame,
            v37_frame,
        ]:

            for col in [
                "label", "subject_id", "site"
            ]:

                assert np.array_equal(
                    frame[col], meta[col]
                )

        folds = reference_frame.fold.to_numpy()

        assert np.array_equal(
            folds, v37_frame.fold.to_numpy()
        )

        assert len(np.unique(folds)) == 5

        reference = reference_frame.v18.to_numpy()

        assert np.array_equal(
            reference,
            v37_frame.v18_reference.to_numpy(),
        )

        old = cache(
            f"benchmark_v37/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            old["classes"], LABELS
        )

        v36 = check(
            old["v36_finalist"], len(y)
        )

        reconstructed = np.mean([
            check(old[name], len(y))
            for name in [
                "catboost",
                "trees",
                "svm",
                "lightgbm",
            ]
        ], axis=0)

        assert np.allclose(
            reconstructed, v36,
            atol=1e-7,
        )

        assert np.array_equal(
            LABELS[v36.argmax(axis=1)],
            v37_frame.v36_finalist.to_numpy(),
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

        for fold in sorted(
            np.unique(folds)
        ):

            tr = np.flatnonzero(folds != fold)
            va = np.flatnonzero(folds == fold)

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

            elastic[va] = check(p, len(va))

            ensemble[va] = check(
                .8*v36[va] + .2*p,
                len(va),
            )

            candidates = {
                "v18_reference": reference[va],
                "v36_reference": LABELS[
                    v36[va].argmax(axis=1)
                ],
                "elastic_only": LABELS[
                    p.argmax(axis=1)
                ],
                "v39_finalist": LABELS[
                    ensemble[va].argmax(axis=1)
                ],
            }

            print(f"\nOuter fold: {fold}")

            for name, pred in candidates.items():

                score = macro(
                    y[va], pred, LABELS
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                print(
                    f"{name}: {score:.6f}"
                )

            coverage[va] += 1

        assert np.all(coverage == 1)

        check(elastic, len(y))
        check(ensemble, len(y))

        predictions = {
            "v18_reference": reference,
            "v36_reference": LABELS[
                v36.argmax(axis=1)
            ],
            "elastic_only": LABELS[
                elastic.argmax(axis=1)
            ],
            "v39_finalist": LABELS[
                ensemble.argmax(axis=1)
            ],
        }

        frame = meta.copy()
        frame["fold"] = folds

        for name, pred in predictions.items():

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
                "fold_std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                **metrics(y, pred),
                "corrected_vs_v18": int(
                    np.sum(
                        (reference != y)
                        & (pred == y)
                    )
                ),
                "new_errors_vs_v18": int(
                    np.sum(
                        (reference == y)
                        & (pred != y)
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
            v39_finalist=ensemble,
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

    ranking["fresh_average"] = (
        ranking.fresh_a
        + ranking.fresh_b
    )/2

    ranking["gain_vs_v18_pp"] = 100*(
        ranking.fresh_average
        - ranking.loc[
            "v18_reference",
            "fresh_average",
        ]
    )

    ranking["gain_vs_v36_pp"] = 100*(
        ranking.fresh_average
        - ranking.loc[
            "v36_reference",
            "fresh_average",
        ]
    )

    ranking = ranking.sort_values(
        "fresh_average", ascending=False
    )

    ranking.to_csv(
        DEST/"model_ranking.csv"
    )

    print("\n=== V40 FINALIST RANKING ===")
    print(ranking.round(6).to_string())

    print("\n=== V40 FULL COMPARISON ===")
    print(summary.round(6).to_string(index=False))

    candidate = ranking.loc["v39_finalist"]
    reference = ranking.loc["v18_reference"]
    v36 = ranking.loc["v36_reference"]

    checks = {
        "Average degradation vs V18 <= 0.30 pp":
            candidate.fresh_average
            >= reference.fresh_average-.003,

        "Fresh A degradation <= 0.50 pp":
            candidate.fresh_a
            >= reference.fresh_a-.005,

        "Fresh B degradation <= 0.50 pp":
            candidate.fresh_b
            >= reference.fresh_b-.005,

        "Additional grouped improvement over V36":
            candidate.fresh_average
            > v36.fresh_average,
    }

    for protocol in ["fresh_a", "fresh_b"]:

        table = summary[
            summary.protocol == protocol
        ].set_index("model")

        a = table.loc["v39_finalist"]
        b = table.loc["v18_reference"]

        checks[
            f"{protocol}: at most one additional missed fall"
        ] = (
            a.falls_detected
            >= b.falls_detected-1
        )

        checks[
            f"{protocol}: at most one additional false fall"
        ] = (
            a.false_falls
            <= b.false_falls+1
        )

    print("\n=== V40 ACCEPTANCE GATE ===")

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        "\nCandidate decision:",
        "ACCEPT" if all(checks.values())
        else "HOLD",
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Historical V39 folds reproduced: 5/5")
    print("Additional grouped folds: 10")
    print("Outer subject overlap: 0")
    print("Reference subjects: training only")
    print("V36 cached probabilities: verified")
    print("Candidate architecture: frozen")
    print("Ensemble weights: unchanged")
    print("Direct six-class predictions: YES")
    print("Test data accessed: No")
    print("External data: No")
    print("Deep learning: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V40 finalist assessment completed.")


if __name__ == "__main__":
    main()
