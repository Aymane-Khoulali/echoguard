"""EchoGuard V16: environment-balanced specialist learning."""

import time
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v10 import build_matrices
from src.benchmark_v13 import soft_hierarchy
from src.benchmark_v14 import (
    distance_kernel,
    positive_embedding,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v16"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 42
C = 3.0
CALIBRATION_C = 10.0

STRENGTHS = {
    "uniform": 0.0,
    "moderate": 0.5,
    "balanced": 1.0,
}


def macro(y, pred, labels=LABELS):

    return f1_score(
        y, pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


def training_weights(y, groups, sites, strength):
    """Balance classes, sites within classes,
    and subjects within class-site combinations."""

    frame = pd.DataFrame({
        "label": y,
        "subject": groups,
        "site": sites,
    })

    n_sites = (
        frame.groupby("label")["site"]
        .transform("nunique")
        .to_numpy(dtype=float)
    )

    n_subjects = (
        frame.groupby(["label", "site"])["subject"]
        .transform("nunique")
        .to_numpy(dtype=float)
    )

    n_recordings = (
        frame.groupby(
            ["label", "site", "subject"]
        )["subject"]
        .transform("size")
        .to_numpy(dtype=float)
    )

    raw = 1.0 / (
        n_sites * n_subjects * n_recordings
    )

    weights = raw ** strength

    # Keep the effective regularization scale comparable.
    weights /= weights.mean()

    assert np.isfinite(weights).all()
    assert np.all(weights > 0)
    assert np.isclose(weights.mean(), 1)

    return weights


def decision_scores(
    S, D, tr, va, rmap,
    y, groups, sites,
):

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    assert set(y[tr]) == {4, 5}

    # All preprocessing fitted exclusively
    # on the current training subjects.
    scaler = StandardScaler()

    a_shape = scaler.fit_transform(S[tr])
    b_shape = scaler.transform(S[va])

    K, Q = distance_kernel(
        D, tr, va, rmap, groups
    )

    a_kernel, b_kernel, _, _ = (
        positive_embedding(K, Q)
    )

    scores = {}
    diagnostics = {}

    for name, strength in STRENGTHS.items():

        weights = training_weights(
            y[tr],
            groups[tr],
            sites[tr],
            strength,
        )

        diagnostics[name] = {
            "min_weight": float(weights.min()),
            "max_weight": float(weights.max()),
            "effective_sample_size": float(
                weights.sum() ** 2
                / np.sum(weights ** 2)
            ),
        }

        shape_model = SVC(
            C=C,
            kernel="rbf",
            gamma="scale",
        )

        shape_model.fit(
            a_shape,
            y[tr],
            sample_weight=weights,
        )

        kernel_model = SVC(
            C=C,
            kernel="linear",
        )

        kernel_model.fit(
            a_kernel,
            y[tr],
            sample_weight=weights,
        )

        assert np.array_equal(
            shape_model.classes_, PAIR
        )

        assert np.array_equal(
            kernel_model.classes_, PAIR
        )

        scores[f"{name}_shape"] = (
            shape_model.decision_function(
                b_shape
            )
        )

        scores[f"{name}_elastic"] = (
            kernel_model.decision_function(
                b_kernel
            )
        )

    for score in scores.values():

        assert score.shape == (len(va),)
        assert np.isfinite(score).all()

    return scores, diagnostics


def calibrated_experts(
    S, D, train, validation,
    rmap, y, groups, sites,
):

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    keys = [
        f"{name}_{expert}"
        for name in STRENGTHS
        for expert in ["shape", "elastic"]
    ]

    inner = {
        key: np.full(len(train), np.nan)
        for key in keys
    }

    coverage = np.zeros(len(train), dtype=int)

    for it, iv in cv.split(
        train, y[train], groups[train]
    ):

        tr = train[it]
        va = train[iv]

        scores, _ = decision_scores(
            S, D, tr, va, rmap,
            y, groups, sites,
        )

        for key in keys:
            inner[key][iv] = scores[key]

        coverage[iv] += 1

    assert np.all(coverage == 1)

    outer, diagnostics = decision_scores(
        S, D, train, validation,
        rmap, y, groups, sites,
    )

    probs = {}

    for key in keys:

        assert np.isfinite(inner[key]).all()

        # Identical unweighted calibration for all
        # variants isolates the training-weight effect.
        calibrator = LogisticRegression(
            C=CALIBRATION_C,
            max_iter=2000,
            random_state=SEED,
        )

        calibrator.fit(
            inner[key].reshape(-1, 1),
            y[train],
        )

        assert np.array_equal(
            calibrator.classes_, PAIR
        )

        p = calibrator.predict_proba(
            outer[key].reshape(-1, 1)
        )

        assert np.isfinite(p).all()
        assert np.allclose(p.sum(axis=1), 1)

        probs[key] = p

    return probs, diagnostics


def predict(general, specialist):

    return LABELS[np.argmax(
        soft_hierarchy(general, specialist),
        axis=1,
    )]


def main():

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

    shape = np.load(
        OUTPUT / "features_v8/train_features.npz",
        allow_pickle=False,
    )

    sequence = np.load(
        OUTPUT / "features_v10/train_sequences.npz",
        allow_pickle=False,
    )

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    for cache in [shape, sequence, original]:

        assert np.array_equal(
            cache["sample_ids"], ids
        )

    assert np.array_equal(
        original["labels"], y
    )

    S = shape["X"]
    X = sequence["X"]

    assert np.isfinite(S).all()
    assert np.isfinite(X).all()

    pair_mask = np.isin(y, PAIR)
    refs = np.flatnonzero(pair_mask)
    query = np.arange(len(y))

    assert len(refs) == 472

    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    print("=== ECHOGUARD V16 BALANCED LEARNING ===")

    _, D = build_matrices(X, query, refs)

    assert D.shape == (len(y), len(refs))
    assert np.isfinite(D).all()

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
    ]

    for name in STRENGTHS:

        names.extend([
            f"v16_{name}",
            f"v16_{name}_hybrid",
        ])

    fold_rows = []
    summary_rows = []
    weight_rows = []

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

        general = v13["general_fused"]
        stack = v13["specialist_all"]
        elastic = v14["v14_elastic_hybrid"]

        for p in [general, stack, elastic]:

            assert np.isfinite(p).all()
            assert np.allclose(p.sum(axis=1), 1)

        ref13 = pd.read_csv(
            OUTPUT / "benchmark_v13"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        ref14 = pd.read_csv(
            OUTPUT / "benchmark_v14"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        for ref in [ref13, ref14]:

            for field in ["label", "subject_id", "site"]:

                assert np.array_equal(
                    ref[field].to_numpy(),
                    meta[field].to_numpy(),
                )

        old = ref13.v13_full_soft.to_numpy()

        assert np.array_equal(
            predict(general, stack),
            old,
        )

        assert np.array_equal(
            predict(general, elastic),
            ref14.v14_elastic_hybrid.to_numpy(),
        )

        outputs = {
            name: np.full((len(y), 2), np.nan)
            for name in names
        }

        outputs["v13_control"] = stack.copy()
        outputs["v14_control"] = elastic.copy()

        expert_oof = {
            f"{name}_{expert}": np.full(
                (len(y), 2), np.nan
            )
            for name in STRENGTHS
            for expert in ["shape", "elastic"]
        }

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            print(f"\nFold/site: {fold}", flush=True)

            probs, diagnostics = calibrated_experts(
                S, D, pair_tr, va,
                rmap, y, groups, sites,
            )

            for key, p in probs.items():
                expert_oof[key][va] = p

            for name in STRENGTHS:

                combined = (
                    probs[f"{name}_shape"]
                    + probs[f"{name}_elastic"]
                ) / 2

                outputs[f"v16_{name}"][va] = (
                    combined
                )

                # Conservative fixed fusion:
                # 75% protected V13 specialist,
                # 25% new weighted specialist.
                outputs[f"v16_{name}_hybrid"][va] = (
                    0.75 * stack[va]
                    + 0.25 * combined
                )

                weight_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "weighting": name,
                    **diagnostics[name],
                })

            observed = np.unique(y[va])

            for name in names:

                pred = predict(
                    general[va],
                    outputs[name][va],
                )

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

            assert np.isfinite(p).all()
            assert np.allclose(p.sum(axis=1), 1)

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
            assert np.isfinite(p).all()

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=PAIR,
            **outputs,
            **expert_oof,
        )

    details = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows)
    weights = pd.DataFrame(weight_rows)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    weights.to_csv(
        DEST / "weight_diagnostics.csv", index=False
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

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V16 WEIGHT DIAGNOSTICS ===")

    print(
        weights.groupby("weighting")[
            [
                "min_weight",
                "max_weight",
                "effective_sample_size",
            ]
        ].mean().to_string()
    )

    print("\n=== V16 MODEL RANKING ===")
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
    print("Inner subject leakage: 0")
    print("Weights calculated inside training folds")
    print("Site used as predictive input: No")
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )
    print("PASS: V16 balanced learning benchmark completed.")


if __name__ == "__main__":
    main()
