"""EchoGuard V15: grouped phase-dynamics evaluation."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    confusion_matrix,
)

from src.features_v2 import ROOT, DATA
from src.benchmark_v8 import shape_svm
from src.benchmark_v13 import (
    multiclass_svm,
    soft_hierarchy,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v15"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

PHASE_WEIGHT = 0.25
GENERAL_WEIGHT = 0.10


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

    p = soft_hierarchy(
        general, specialist
    )

    return LABELS[
        np.argmax(p, axis=1)
    ]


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

    assert meta.sample_id.is_unique
    assert len(meta) == 1331

    pair_mask = np.isin(y, PAIR)

    shape = np.load(
        OUTPUT / "features_v8/train_features.npz",
        allow_pickle=False,
    )

    phase = np.load(
        OUTPUT / "features_v15/train_features.npz",
        allow_pickle=False,
    )

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    for cache in [shape, phase, original]:

        assert np.array_equal(
            cache["sample_ids"], ids
        )

    assert np.array_equal(
        original["labels"], y
    )

    P = phase["X"]
    S = shape["X"]

    SP = np.column_stack([S, P])

    assert np.isfinite(P).all()
    assert np.isfinite(SP).all()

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
        "v15_phase",
        "v15_phase_hybrid",
        "v15_shape_phase_hybrid",
        "v15_general",
        "v15_full",
    ]

    fold_rows = []
    summary_rows = []
    binary_rows = []

    print("=== ECHOGUARD V15 PHASE BENCHMARK ===")
    print("Phase features:", P.shape)
    print("Joint shape-phase features:", SP.shape)

    for protocol, splits in protocols.items():

        print(f"\n=== PROTOCOL: {protocol} ===")

        v13 = np.load(
            OUTPUT / "benchmark_v13"
            / f"probabilities_{protocol}.npz",
            allow_pickle=False,
        )

        v14 = np.load(
            OUTPUT / "benchmark_v14"
            / f"probabilities_{protocol}.npz",
            allow_pickle=False,
        )

        for cache in [v13, v14]:

            assert np.array_equal(
                cache["sample_ids"], ids
            )

        assert np.array_equal(
            v13["general_classes"], LABELS
        )

        assert np.array_equal(
            v13["specialist_classes"], PAIR
        )

        assert np.array_equal(
            v14["classes"], PAIR
        )

        general = check(
            v13["general_fused"],
            len(y), 6,
        )

        stack = check(
            v13["specialist_all"],
            len(y), 2,
        )

        elastic = check(
            v14["v14_elastic_hybrid"],
            len(y), 2,
        )

        reference = pd.read_csv(
            OUTPUT / "benchmark_v13"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        old14 = pd.read_csv(
            OUTPUT / "benchmark_v14"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        for ref in [reference, old14]:

            for field in [
                "label", "subject_id", "site"
            ]:

                assert np.array_equal(
                    ref[field].to_numpy(),
                    meta[field].to_numpy(),
                )

        old_pred = (
            reference.v13_full_soft.to_numpy()
        )

        assert np.array_equal(
            predict(general, stack),
            old_pred,
        )

        assert np.array_equal(
            predict(general, elastic),
            old14.v14_elastic_hybrid.to_numpy(),
        )

        predictions = {
            name: np.full(len(y), -1, dtype=int)
            for name in names
        }

        phase_oof = np.full(
            (len(y), 2), np.nan
        )

        joint_oof = np.full(
            (len(y), 2), np.nan
        )

        general_oof = np.full(
            (len(y), 6), np.nan
        )

        coverage = np.zeros(
            len(y), dtype=int
        )

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            assert set(y[pair_tr]) == {4, 5}
            assert set(y[tr]) == set(LABELS)

            print(f"\nFold/site: {fold}", flush=True)

            phase_model = shape_svm(
                P[pair_tr],
                y[pair_tr],
                groups[pair_tr],
            )

            joint_model = shape_svm(
                SP[pair_tr],
                y[pair_tr],
                groups[pair_tr],
            )

            multiclass = multiclass_svm(
                P[tr],
                y[tr],
                groups[tr],
                scale=True,
            )

            assert np.array_equal(
                phase_model.classes_, PAIR
            )

            assert np.array_equal(
                joint_model.classes_, PAIR
            )

            assert np.array_equal(
                multiclass.classes_, LABELS
            )

            p_phase = check(
                phase_model.predict_proba(P[va]),
                len(va), 2,
            )

            p_joint = check(
                joint_model.predict_proba(SP[va]),
                len(va), 2,
            )

            p_general = check(
                multiclass.predict_proba(P[va]),
                len(va), 6,
            )

            phase_oof[va] = p_phase
            joint_oof[va] = p_joint
            general_oof[va] = p_general

            hybrid = check(
                (1 - PHASE_WEIGHT) * stack[va]
                + PHASE_WEIGHT * p_phase,
                len(va), 2,
            )

            joint_hybrid = check(
                (1 - PHASE_WEIGHT) * stack[va]
                + PHASE_WEIGHT * p_joint,
                len(va), 2,
            )

            fused_general = check(
                (1 - GENERAL_WEIGHT) * general[va]
                + GENERAL_WEIGHT * p_general,
                len(va), 6,
            )

            candidates = {
                "v13_control": (
                    general[va], stack[va]
                ),
                "v14_control": (
                    general[va], elastic[va]
                ),
                "v15_phase": (
                    general[va], p_phase
                ),
                "v15_phase_hybrid": (
                    general[va], hybrid
                ),
                "v15_shape_phase_hybrid": (
                    general[va], joint_hybrid
                ),
                "v15_general": (
                    fused_general, stack[va]
                ),
                "v15_full": (
                    fused_general, joint_hybrid
                ),
            }

            observed = np.unique(y[va])
            binary_mask = pair_mask[va]

            for name, (g, s) in candidates.items():

                pred = predict(g, s)

                predictions[name][va] = pred

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                binary_pred = PAIR[
                    np.argmax(
                        s[binary_mask], axis=1
                    )
                ]

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "binary_f1": macro(
                        y[va][binary_mask],
                        binary_pred,
                        PAIR,
                    ),
                })

                print(f"{name}: F1={score:.6f}")

            coverage[va] += 1

            print(
                f"Fold duration: "
                f"{time.perf_counter()-fold_start:.2f}s",
                flush=True,
            )

        assert np.all(coverage == 1)

        for p in [
            phase_oof, joint_oof, general_oof
        ]:

            assert np.isfinite(p).all()

        frame = meta.copy()

        for name, pred in predictions.items():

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

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            total = int(np.sum(pred != y))

            pair_errors = int(
                cm[3, 4] + cm[4, 3]
            )

            summary_rows.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "pair_errors": pair_errors,
                "other_errors": total - pair_errors,
                "total_errors": total,
                "fall_recall": (
                    cm[5, 5] / cm[5].sum()
                ),
                "false_falls": int(np.sum(
                    (y != 6) & (pred == 6)
                )),
                "corrected_vs_v13": int(np.sum(
                    (old_pred != y) & (pred == y)
                )),
                "new_errors_vs_v13": int(np.sum(
                    (old_pred == y) & (pred != y)
                )),
            })

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            general_classes=LABELS,
            specialist_classes=PAIR,
            phase_specialist=phase_oof,
            shape_phase_specialist=joint_oof,
            phase_general=general_oof,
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
        ranking.original
        + ranking.alternative
    ) / 2

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V15 BINARY DIAGNOSTICS ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V15 MODEL RANKING ===")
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
    print("V13 and V14 references reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner grouped calibration: YES")
    print("Phase extraction: recording-local")
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )
    print("PASS: V15 phase benchmark completed.")


if __name__ == "__main__":
    main()
