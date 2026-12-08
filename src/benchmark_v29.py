"""EchoGuard V29: coherent motion ablation."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v8 import shape_svm
from src.benchmark_v13 import (
    multiclass_svm,
    soft_hierarchy,
)
from src.benchmark_v26 import macro, check

OUTPUT = ROOT/"outputs"
DEST = OUTPUT/"benchmark_v29"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

NAMES = [
    "v18_control",
    "amplitude_specialist",
    "phase_specialist",
    "joint_specialist",
    "specialist_hybrid",
    "new_general",
    "general_hybrid",
    "full_hybrid",
]


def fit_experts(A, P, V, tr, va, y, groups):

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    pair_tr = tr[np.isin(y[tr], PAIR)]

    J = np.column_stack([A, P])

    result = {}

    for name, X in [
        ("amplitude", A),
        ("phase", P),
        ("joint", J),
    ]:

        model = shape_svm(
            X[pair_tr],
            y[pair_tr],
            groups[pair_tr],
        )

        assert np.array_equal(
            model.classes_, PAIR
        )

        result[name] = check(
            model.predict_proba(X[va]),
            len(va), 2,
        )

    # Include existing V3 features so that the
    # general classifier retains Doppler information.

    X_general = np.column_stack([
        V, A, P
    ])

    general = multiclass_svm(
        X_general[tr],
        y[tr],
        groups[tr],
        scale=True,
    )

    assert np.array_equal(
        general.classes_, LABELS
    )

    result["general"] = check(
        general.predict_proba(X_general[va]),
        len(va), 6,
    )

    return result


def compose(general, specialist):

    return check(
        soft_hierarchy(general, specialist),
        len(general), 6,
    )


def candidates(g, s, experts):

    s_hybrid = (
        .75*s + .25*experts["joint"]
    )

    g_hybrid = (
        .75*g + .25*experts["general"]
    )

    return {
        "v18_control": compose(g, s),

        "amplitude_specialist": compose(
            g, experts["amplitude"]
        ),

        "phase_specialist": compose(
            g, experts["phase"]
        ),

        "joint_specialist": compose(
            g, experts["joint"]
        ),

        "specialist_hybrid": compose(
            g, s_hybrid
        ),

        "new_general": compose(
            experts["general"], s
        ),

        "general_hybrid": compose(
            g_hybrid, s
        ),

        "full_hybrid": compose(
            g_hybrid, s_hybrid
        ),
    }


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA/"train/metadata.csv"
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(y) == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    def load(relative):

        cache = np.load(
            OUTPUT/relative,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], ids
        )

        return cache

    cache = load(
        "features_v29/train_features.npz"
    )

    A = cache["X_amplitude"]
    P = cache["X_phase"]

    V = load(
        "features_v3/train_features.npz"
    )["X"]

    assert A.shape == (1331, 192)
    assert P.shape == (1331, 816)
    assert V.shape == (1331, 280)

    for X in [A, P, V]:
        assert np.isfinite(X).all()

    original = load(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    alternative = pd.read_csv(
        OUTPUT/"robustness_v1/oof_predictions.csv"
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

        assert site not in sites[tr]

        protocols["unseen_site"].append(
            (str(site), tr, va)
        )

    fold_rows = []
    summary = []
    binary_rows = []

    print("=== ECHOGUARD V29 COHERENT MOTION ===")
    print("Amplitude matrix:", A.shape)
    print("Phase matrix:", P.shape)

    for protocol, splits in protocols.items():

        print(f"\n=== PROTOCOL: {protocol} ===")

        v13 = load(
            f"benchmark_v13/probabilities_{protocol}.npz"
        )

        v18 = load(
            f"benchmark_v18/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            v13["general_classes"], LABELS
        )

        assert np.array_equal(
            v18["classes"], PAIR
        )

        g = check(
            v13["general_fused"], len(y), 6
        )

        s = check(
            v18["v18_orientation_hybrid"],
            len(y), 2,
        )

        baseline = compose(g, s)

        reference = LABELS[
            baseline.argmax(axis=1)
        ]

        historical = pd.read_csv(
            OUTPUT/"benchmark_v18"
            /f"oof_{protocol}.csv"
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
            name: np.full((len(y), 6), np.nan)
            for name in NAMES
        }

        experts_oof = {
            name: np.full((len(y), 2), np.nan)
            for name in ["amplitude", "phase", "joint"]
        }

        general_oof = np.full(
            (len(y), 6), np.nan
        )

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            print(f"\nFold/site: {fold}", flush=True)

            experts = fit_experts(
                A, P, V, tr, va, y, groups
            )

            for name in experts_oof:
                experts_oof[name][va] = experts[name]

            general_oof[va] = experts["general"]

            probabilities = candidates(
                g[va], s[va], experts
            )

            observed = np.unique(y[va])

            for name, p in probabilities.items():

                outputs[name][va] = p

                pred = LABELS[p.argmax(axis=1)]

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

            binary = np.isin(y[va], PAIR)

            for name, p in [
                ("v18", s[va]),
                ("amplitude", experts["amplitude"]),
                ("phase", experts["phase"]),
                ("joint", experts["joint"]),
                ("hybrid", .75*s[va]+.25*experts["joint"]),
            ]:

                pred = PAIR[
                    p[binary].argmax(axis=1)
                ]

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "binary_f1": macro(
                        y[va][binary], pred, PAIR
                    ),
                })

            coverage[va] += 1

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name, p in outputs.items():

            check(p, len(y), 6)

            pred = LABELS[p.argmax(axis=1)]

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

            summary.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "total_errors": int(np.sum(y != pred)),
                "pair_errors": int(cm[3, 4]+cm[4, 3]),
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

        assert np.array_equal(
            frame["v18_control"], reference
        )

        frame.to_csv(
            DEST/f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST/f"probabilities_{protocol}.npz",
            sample_ids=ids,
            general_classes=LABELS,
            specialist_classes=PAIR,
            new_general_raw=check(
                general_oof, len(y), 6
            ),
            **{
                f"expert_{k}": check(v, len(y), 2)
                for k, v in experts_oof.items()
            },
            **outputs,
        )

    summary = pd.DataFrame(summary)
    folds = pd.DataFrame(fold_rows)
    binary = pd.DataFrame(binary_rows)

    summary.to_csv(
        DEST/"model_comparison.csv",
        index=False,
    )

    folds.to_csv(
        DEST/"fold_metrics.csv",
        index=False,
    )

    binary.to_csv(
        DEST/"binary_metrics.csv",
        index=False,
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original+ranking.alternative
    )/2

    ranking["gain_vs_v18_pp"] = 100*(
        ranking.grouped_average
        -ranking.loc["v18_control", "grouped_average"]
    )

    ranking = ranking.sort_values(
        "grouped_average", ascending=False
    )

    ranking.to_csv(
        DEST/"model_ranking.csv"
    )

    print("\n=== V29 BINARY DIAGNOSTICS ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean().unstack().to_string()
    )

    print("\n=== V29 MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== V29 FULL COMPARISON ===")
    print(summary.to_string(index=False))

    site = folds[
        folds.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    print("\n=== V29 SITE COMPARISON ===")
    print(site.to_string())

    site.to_csv(
        DEST/"site_comparison.csv"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("V18 reference reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject overlap: 0")
    print("Grouped calibration: YES")
    print("External data: No")
    print("Pretrained models: No")
    print("Deep learning: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V29 coherent motion benchmark completed.")


if __name__ == "__main__":
    main()
