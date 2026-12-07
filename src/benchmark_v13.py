"""EchoGuard V13: multiclass fusion and soft hierarchy."""

import time
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v7 import refine
from src.benchmark_v10 import (
    build_matrices,
    calibrated_neighbor,
)
from src.benchmark_v11 import (
    inner_predictions,
    stacking_features,
    reliability_features,
    SEED,
    STACKING_C,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v13"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

GENERAL_BLEND = 0.20
SPECIALIST_WEIGHT = 0.50


def macro(y, pred, labels=LABELS):

    return f1_score(
        y, pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


def checked(p, n, classes):

    assert p.shape == (n, classes)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def multiclass_svm(X, y, groups, scale):

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    splits = list(cv.split(X, y, groups))

    for tr, va in splits:

        assert not (
            set(groups[tr]) & set(groups[va])
        )

        assert set(y[tr]) == set(LABELS)

    estimator = SVC(
        C=3,
        kernel="rbf",
        gamma="scale",
    )

    if scale:
        estimator = make_pipeline(
            StandardScaler(),
            estimator,
        )

    model = CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=splits,
        ensemble=False,
    )

    model.fit(X, y)

    assert np.array_equal(
        model.classes_, LABELS
    )

    return model


def soft_hierarchy(general, specialist):

    """Redistribute pair probability mass, then compare all classes."""

    p = general.copy()

    mass = general[:, 3:5].sum(
        axis=1, keepdims=True
    )

    p[:, 3:5] = (
        (1 - SPECIALIST_WEIGHT)
        * general[:, 3:5]
        + SPECIALIST_WEIGHT
        * mass
        * specialist
    )

    checked(p, len(p), 6)

    assert np.allclose(
        p[:, 3:5].sum(axis=1),
        general[:, 3:5].sum(axis=1),
    )

    return p


def full_stack(
    S, D, pair_tr, va,
    qmap, rmap, y, groups,
    svm_probability,
):

    ps_inner, dtw_inner, rel_inner = (
        inner_predictions(
            S, D, pair_tr,
            qmap, rmap, y, groups,
        )
    )

    stack = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=STACKING_C,
            max_iter=2000,
            random_state=SEED,
        ),
    )

    stack.fit(
        stacking_features(
            ps_inner,
            dtw_inner,
            rel_inner,
        ),
        y[pair_tr],
    )

    assert np.array_equal(
        stack.classes_, PAIR
    )

    dtw_probability = checked(
        calibrated_neighbor(
            D, pair_tr, va,
            qmap, rmap, y, groups,
        ),
        len(va),
        2,
    )

    rel = reliability_features(
        svm_probability,
        dtw_probability,
        D, va, pair_tr,
        qmap, rmap, groups,
    )

    return checked(
        stack.predict_proba(
            stacking_features(
                svm_probability,
                dtw_probability,
                rel,
            )
        ),
        len(va),
        2,
    )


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

    shape_cache = np.load(
        OUTPUT / "features_v8/train_features.npz",
        allow_pickle=False,
    )

    sequence_cache = np.load(
        OUTPUT / "features_v10/train_sequences.npz",
        allow_pickle=False,
    )

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    for cache in [
        shape_cache,
        sequence_cache,
        original,
    ]:
        assert np.array_equal(
            ids, cache["sample_ids"]
        )

    assert np.array_equal(
        y, original["labels"]
    )

    S = shape_cache["X"]
    sequences = sequence_cache["X"]

    assert S.shape == (1331, 992)
    assert sequences.shape == (1331, 32, 19)

    assert np.isfinite(S).all()
    assert np.isfinite(sequences).all()

    # Keep the relative physical channel weights
    # established in V10.
    T = sequences.reshape(len(y), -1)

    refs = np.flatnonzero(
        np.isin(y, PAIR)
    )

    query = np.arange(len(y))

    qmap = query.copy()
    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    assert len(refs) == 472

    print("=== ECHOGUARD V13 SOFT HIERARCHY ===")

    print("Shape features:", S.shape)
    print("Temporal features:", T.shape)

    _, D = build_matrices(
        sequences, query, refs
    )

    assert D.shape == (1331, 472)
    assert np.isfinite(D).all()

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
        "v11_control",
        "v13_soft_gate",
        "v13_multiclass",
        "v13_new_gate",
        "v13_full_soft",
    ]

    fold_rows = []
    summary_rows = []

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        previous = np.load(
            OUTPUT / "robustness_v10"
            / f"probabilities_{protocol}.npz",
            allow_pickle=False,
        )

        stack_cache = np.load(
            OUTPUT / "benchmark_v11"
            / f"probabilities_{protocol}.npz",
            allow_pickle=False,
        )

        for cache in [
            previous, stack_cache
        ]:

            assert np.array_equal(
                ids, cache["sample_ids"]
            )

        assert np.array_equal(
            previous["general_classes"], LABELS
        )

        assert np.array_equal(
            previous["specialist_classes"], PAIR
        )

        assert np.array_equal(
            stack_cache["classes"], PAIR
        )

        general = checked(
            previous["general"], len(y), 6
        )

        svm_pair = checked(
            previous["v8_specialist"], len(y), 2
        )

        old_stack = checked(
            stack_cache["v11_stacking"], len(y), 2
        )

        reference = pd.read_csv(
            OUTPUT / "benchmark_v11"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        for field in ["label", "subject_id", "site"]:

            assert np.array_equal(
                reference[field].to_numpy(),
                meta[field].to_numpy(),
            )

        old_pred = reference.v11_stacking.to_numpy()

        assert np.array_equal(
            refine(general, old_stack, weight=0.5),
            old_pred,
        )

        predictions = {
            name: np.full(len(y), -1, dtype=int)
            for name in names
        }

        shape_oof = np.full(
            (len(y), 6), np.nan
        )

        sequence_oof = np.full(
            (len(y), 6), np.nan
        )

        fused_oof = np.full(
            (len(y), 6), np.nan
        )

        stack_oof = np.full(
            (len(y), 2), np.nan
        )

        coverage = np.zeros(
            len(y), dtype=int
        )

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[tr]) == set(LABELS)

            print(f"\nFold/site: {fold}", flush=True)

            # Reconstruct the original nested V11 stack,
            # but obtain valid binary probabilities for
            # every outer validation recording.

            pair_tr = tr[np.isin(y[tr], PAIR)]

            stack = full_stack(
                S, D, pair_tr, va,
                qmap, rmap, y, groups,
                svm_pair[va],
            )

            original_gate = np.isin(
                LABELS[np.argmax(general[va], axis=1)],
                PAIR,
            )

            assert np.allclose(
                stack[original_gate],
                old_stack[va][original_gate],
                rtol=1e-6,
                atol=1e-7,
            ), "V11 stacking reproduction failed"

            # Independent six-class shape classifier.
            shape_model = multiclass_svm(
                S[tr],
                y[tr],
                groups[tr],
                scale=True,
            )

            p_shape = checked(
                shape_model.predict_proba(S[va]),
                len(va),
                6,
            )

            # Independent six-class temporal classifier.
            sequence_model = multiclass_svm(
                T[tr],
                y[tr],
                groups[tr],
                scale=False,
            )

            p_sequence = checked(
                sequence_model.predict_proba(T[va]),
                len(va),
                6,
            )

            complementary = (
                p_shape + p_sequence
            ) / 2

            fused = checked(
                (1 - GENERAL_BLEND) * general[va]
                + GENERAL_BLEND * complementary,
                len(va),
                6,
            )

            shape_oof[va] = p_shape
            sequence_oof[va] = p_sequence
            fused_oof[va] = fused
            stack_oof[va] = stack

            fold_predictions = {

                "v11_control": refine(
                    general[va],
                    stack,
                    weight=0.5,
                ),

                "v13_soft_gate": LABELS[
                    np.argmax(
                        soft_hierarchy(
                            general[va], stack
                        ),
                        axis=1,
                    )
                ],

                "v13_multiclass": LABELS[
                    np.argmax(fused, axis=1)
                ],

                "v13_new_gate": refine(
                    fused,
                    stack,
                    weight=0.5,
                ),

                "v13_full_soft": LABELS[
                    np.argmax(
                        soft_hierarchy(
                            fused, stack
                        ),
                        axis=1,
                    )
                ],
            }

            assert np.array_equal(
                fold_predictions["v11_control"],
                old_pred[va],
            )

            observed = np.unique(y[va])

            for name, pred in fold_predictions.items():

                predictions[name][va] = pred

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": float(score),
                })

                print(f"{name}: F1={score:.6f}")

            coverage[va] += 1

            print(
                "Fold duration:",
                round(time.perf_counter()-fold_start, 2),
                flush=True,
            )

        assert np.all(coverage == 1)

        for cache in [
            shape_oof,
            sequence_oof,
            fused_oof,
            stack_oof,
        ]:

            assert np.isfinite(cache).all()

        frame = meta.copy()

        old_gate = np.isin(
            LABELS[np.argmax(general, axis=1)],
            PAIR,
        )

        for name, pred in predictions.items():

            assert set(pred).issubset(set(LABELS))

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

            errors = int(np.sum(y != pred))

            pair_errors = int(
                cm[3, 4] + cm[4, 3]
            )

            summary_rows.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": float(scores.mean()),
                "std": float(scores.std(ddof=1)),
                "worst_fold": float(scores.min()),
                "pooled_f1": float(macro(y, pred)),
                "pair_errors": pair_errors,
                "other_errors": errors - pair_errors,
                "total_errors": errors,
                "missed_falls": int(
                    np.sum((y == 6) & (pred != 6))
                ),
                "false_falls": int(
                    np.sum((y != 6) & (pred == 6))
                ),
                "fall_recall": float(
                    cm[5, 5] / cm[5].sum()
                ),
                "corrected_vs_v11": int(np.sum(
                    (old_pred != y) & (pred == y)
                )),
                "new_errors_vs_v11": int(np.sum(
                    (old_pred == y) & (pred != y)
                )),
                "changed_outside_old_gate": int(np.sum(
                    (~old_gate) & (pred != old_pred)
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
            general_original=general,
            general_shape=shape_oof,
            general_sequence=sequence_oof,
            general_fused=fused_oof,
            specialist_all=stack_oof,
        )

    details = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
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

    print("\n=== V13 MODEL RANKING ===")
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
    print("V11 reference reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner grouped calibration: YES")
    print("All recordings eligible for soft refinement: YES")
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )
    print("PASS: V13 hierarchy benchmark completed.")


if __name__ == "__main__":
    main()
