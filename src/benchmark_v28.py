"""EchoGuard V28: grouped scientific feature ablation."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v8 import shape_svm
from src.models_v28 import fit_specialist
from src.benchmark_v13 import soft_hierarchy

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v28"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

NAMES = [
    "v18_control",
    "wavelet",
    "modulation",
    "combined",
    "selected",
    "trees",
    "wavelet_hybrid",
    "modulation_hybrid",
    "combined_hybrid",
    "selected_hybrid",
    "trees_hybrid",
    "expert_hybrid",
]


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


def predict(general, specialist):

    return LABELS[np.argmax(
        soft_hierarchy(general, specialist),
        axis=1,
    )]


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
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    pair = np.isin(y, PAIR)

    def load_cache(path):

        cache = np.load(
            OUTPUT / path,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], ids
        )

        return cache

    cache = load_cache(
        "features_v28/train_features.npz"
    )

    W = cache["X_wavelet"]
    M = cache["X_modulation"]

    assert W.shape == (1331, 540)
    assert M.shape == (1331, 900)

    J = np.column_stack([W, M])

    matrices = {
        "wavelet": W,
        "modulation": M,
        "combined": J,
        "selected": J,
        "trees": J,
    }

    for matrix in matrices.values():
        assert np.isfinite(matrix).all()

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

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

    summary = []
    binary_rows = []
    fold_rows = []

    print("=== ECHOGUARD V28 MULTISCALE WAVELET ABLATION ===")

    for name, matrix in matrices.items():
        print(name, matrix.shape)

    for protocol, splits in protocols.items():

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
            v18["classes"], PAIR
        )

        general = check(
            v13["general_fused"], len(y), 6
        )

        s18 = check(
            v18["v18_orientation_hybrid"],
            len(y), 2,
        )

        reference = predict(general, s18)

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

        outputs = {
            name: np.full((len(y), 2), np.nan)
            for name in NAMES
        }

        outputs["v18_control"] = s18.copy()

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair[tr]]

            assert set(y[pair_tr]) == {4, 5}

            print(f"\nFold/site: {fold}", flush=True)

            probs = {}

            for name, X in matrices.items():

                if name in ("selected", "trees"):

                    model = fit_specialist(
                        X[pair_tr],
                        y[pair_tr],
                        groups[pair_tr],
                        kind=name,
                    )

                else:

                    model = shape_svm(
                        X[pair_tr],
                        y[pair_tr],
                        groups[pair_tr],
                    )

                assert np.array_equal(
                    model.classes_, PAIR
                )

                p = check(
                    model.predict_proba(X[va]),
                    len(va), 2,
                )

                probs[name] = p

                outputs[name][va] = p

                outputs[f"{name}_hybrid"][va] = (
                    0.75*s18[va] + 0.25*p
                )

            outputs["expert_hybrid"][va] = (
                0.75*s18[va]
                + 0.125*probs["selected"]
                + 0.125*probs["trees"]
            )

            coverage[va] += 1

            binary = pair[va]
            observed = np.unique(y[va])

            for name in NAMES:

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

                binary_pred = PAIR[np.argmax(
                    p[binary], axis=1
                )]

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "binary_f1": macro(
                        y[va][binary],
                        binary_pred,
                        PAIR,
                    ),
                })

                print(f"{name}: F1={score:.6f}")

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name, p in outputs.items():

            check(p, len(y), 2)

            pred = predict(general, p)
            frame[name] = pred

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            scores = np.array([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ])

            summary.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "total_errors": int(
                    np.sum(y != pred)
                ),
                "pair_errors": int(
                    cm[3, 4]+cm[4, 3]
                ),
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

    summary = pd.DataFrame(summary)
    binary = pd.DataFrame(binary_rows)
    folds = pd.DataFrame(fold_rows)

    summary.to_csv(
        DEST / "model_comparison.csv",
        index=False,
    )

    binary.to_csv(
        DEST / "binary_metrics.csv",
        index=False,
    )

    folds.to_csv(
        DEST / "fold_metrics.csv",
        index=False,
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original
        + ranking.alternative
    )/2

    ranking["gain_vs_v18_pp"] = 100*(
        ranking.grouped_average
        - ranking.loc[
            "v18_control", "grouped_average"
        ]
    )

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(DEST / "model_ranking.csv")

    print("\n=== V28 BINARY DIAGNOSTICS ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V28 MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== V28 FULL COMPARISON ===")
    print(summary.to_string(index=False))

    site = folds[
        folds.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    site.to_csv(
        DEST / "site_comparison.csv"
    )

    print("\n=== V28 SITE COMPARISON ===")
    print(site.to_string())

    print("\n=== FINAL VERIFICATION ===")
    print("V18 reference reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject overlap: 0")
    print("Inner grouped calibration: YES")
    print("External data: No")
    print("Pretrained models: No")
    print("Deep learning: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V28 scientific benchmark completed.")


if __name__ == "__main__":
    main()
