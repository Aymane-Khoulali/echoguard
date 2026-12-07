"""EchoGuard V9: evaluate reflection-invariant specialists."""

import time

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v8 import shape_svm
from src.benchmark_v7 import refine

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v9"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])


def augmented_svm(X, reflected, y, groups):
    """Both views stay within their original subject group."""

    X_aug = np.concatenate([
        X, reflected
    ], axis=0)

    y_aug = np.concatenate([y, y])

    groups_aug = np.concatenate([
        groups, groups
    ])

    return shape_svm(
        X_aug, y_aug, groups_aug
    )


def checked_proba(model, X):
    assert np.array_equal(model.classes_, PAIR)

    p = model.predict_proba(X)

    assert p.shape == (len(X), 2)
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1)

    return p


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    pair_mask = np.isin(y, PAIR)

    assert pair_mask.sum() == 472

    v8 = np.load(
        OUTPUT / "features_v8/train_features.npz",
        allow_pickle=False,
    )

    v9 = np.load(
        OUTPUT / "features_v9/train_features.npz",
        allow_pickle=False,
    )

    general_cache = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    for cache in [v8, v9, general_cache]:
        assert np.array_equal(
            ids, cache["sample_ids"]
        )

    assert np.array_equal(
        y, general_cache["labels"]
    )

    assert np.array_equal(
        LABELS, general_cache["classes"]
    )

    X = v8["X"]
    R = v9["X_reflected"]
    I = v9["X_invariant"]

    assert X.shape == R.shape == (1331, 992)
    assert I.shape == (1331, 1984)

    original = general_cache["folds"]

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv"
    ).set_index("sample_id").loc[meta.sample_id]

    assert np.array_equal(
        alternative.label.to_numpy(), y
    )

    assert np.array_equal(
        alternative.subject_id.to_numpy(), groups
    )

    alternative_folds = alternative.fold.to_numpy()

    protocols = {}

    for name, folds in [
        ("original", original),
        ("alternative", alternative_folds),
    ]:
        assert set(folds) == set(range(1, 6))

        protocols[name] = [
            (
                str(fold),
                np.flatnonzero(folds != fold),
                np.flatnonzero(folds == fold),
            )
            for fold in range(1, 6)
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

    candidates = [
        "v8_control",
        "v9_invariant",
        "v9_augmented",
        "v9_hybrid",
    ]

    binary_rows = []
    full_rows = []

    print("=== ECHOGUARD V9 BENCHMARK ===")

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        oof = {
            name: np.full((len(y), 2), np.nan)
            for name in candidates
        }

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            assert set(y[pair_tr]) == {4, 5}

            # Original V8 specialist.
            model = shape_svm(
                X[pair_tr],
                y[pair_tr],
                groups[pair_tr],
            )

            old = checked_proba(
                model, X[va]
            )

            # Invariant feature representation.
            model = shape_svm(
                I[pair_tr],
                y[pair_tr],
                groups[pair_tr],
            )

            invariant = checked_proba(
                model, I[va]
            )

            # Training-only mirrored augmentation.
            model = augmented_svm(
                X[pair_tr],
                R[pair_tr],
                y[pair_tr],
                groups[pair_tr],
            )

            augmented = (
                checked_proba(model, X[va])
                + checked_proba(model, R[va])
            ) / 2

            # Fixed blend of old and new evidence.
            hybrid = (
                0.5 * old
                + 0.25 * invariant
                + 0.25 * augmented
            )

            fold_probas = {
                "v8_control": old,
                "v9_invariant": invariant,
                "v9_augmented": augmented,
                "v9_hybrid": hybrid,
            }

            mask = pair_mask[va]

            assert set(y[va][mask]) == {4, 5}

            print(f"\nFold/site: {fold}")

            for name, p in fold_probas.items():

                assert np.isfinite(p).all()
                assert np.allclose(p.sum(axis=1), 1)

                oof[name][va] = p

                pred = PAIR[
                    np.argmax(p[mask], axis=1)
                ]

                score = f1_score(
                    y[va][mask],
                    pred,
                    labels=PAIR,
                    average="macro",
                    zero_division=0,
                )

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "binary_f1": float(score),
                })

                print(f"{name}: {score:.6f}")

            coverage[va] += 1

        assert np.all(coverage == 1)

        for p in oof.values():
            assert np.isfinite(p).all()

        np.savez_compressed(
            DEST / f"oof_{protocol}.npz",
            sample_ids=ids,
            classes=PAIR,
            **oof,
        )

        # Full architecture evaluation using cached
        # general probabilities from the original folds.

        if protocol == "original":

            general = general_cache[
                "equal_weight_ensemble"
            ]

            assert np.isfinite(general).all()
            assert np.allclose(general.sum(axis=1), 1)

            for name, p in oof.items():

                pred = refine(
                    general, p, weight=0.5
                )

                scores = [
                    f1_score(
                        y[va], pred[va],
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    )
                    for _, _, va in splits
                ]

                cm = confusion_matrix(
                    y, pred, labels=LABELS
                )

                full_rows.append({
                    "model": name,
                    "mean_macro_f1": float(np.mean(scores)),
                    "std_macro_f1": float(np.std(scores, ddof=1)),
                    "pair_errors": int(cm[3, 4] + cm[4, 3]),
                    "total_errors": int(np.sum(pred != y)),
                    "fall_recall": float(
                        cm[5, 5] / cm[5].sum()
                    ),
                })

    details = pd.DataFrame(binary_rows)

    details.to_csv(
        DEST / "binary_fold_metrics.csv",
        index=False,
    )

    summary = (
        details
        .groupby(["protocol", "model"])
        .binary_f1
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.to_csv(
        DEST / "binary_comparison.csv",
        index=False,
    )

    comparison = summary.pivot(
        index="model",
        columns="protocol",
        values="mean",
    )

    print("\n=== BINARY SPECIALIST COMPARISON ===")
    print(comparison.to_string())

    ranking = pd.DataFrame(full_rows).sort_values(
        "mean_macro_f1",
        ascending=False,
    )

    control = ranking.loc[
        ranking.model == "v8_control"
    ].iloc[0]

    assert abs(
        control.mean_macro_f1 - 0.939920
    ) < 1e-5, "V8 control failed to reproduce"

    ranking.to_csv(
        DEST / "full_model_comparison.csv",
        index=False,
    )

    print("\n=== FULL SIX-CLASS COMPARISON ===")
    print(ranking.to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Augmented views grouped by original subject: YES")
    print("Test data accessed: No")
    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("PASS: V9 benchmark completed.")


if __name__ == "__main__":
    main()
