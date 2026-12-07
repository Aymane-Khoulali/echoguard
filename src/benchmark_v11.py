"""EchoGuard V11: nested reliability-aware specialist fusion."""

import time

import numpy as np
import pandas

from scipy.optimize import minimize
from scipy.special import expit, logit

from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v7 import refine
from src.benchmark_v8 import shape_svm
from src.benchmark_v10 import (
    build_matrices,
    calibrated_neighbor,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v11"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 2028
EPS = 1e-6

# Frozen regularization choices.
ADAPTIVE_REG = 0.02
STACKING_C = 0.25


def safe_logit(p):
    return logit(np.clip(p, EPS, 1 - EPS))


def checked_proba(p, n):
    assert p.shape == (n, 2)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)
    return p


def probability_matrix(p5):
    return np.column_stack([1 - p5, p5])


def reliability_features(
    svm_p, dtw_p, D, query, train,
    qmap, rmap, groups
):
    """Confidence and reference-distance indicators."""

    assert not (
        set(groups[query]) & set(groups[train])
    )

    assert np.all(qmap[query] >= 0)
    assert np.all(rmap[train] >= 0)

    # Each query is compared only against its
    # permitted training-fold reference recordings.
    distances = D[np.ix_(
        qmap[query], rmap[train]
    )]

    nearest = distances.min(axis=1)

    svm_logit = safe_logit(svm_p[:, 1])
    dtw_logit = safe_logit(dtw_p[:, 1])

    features = np.column_stack([
        np.abs(svm_logit),
        np.abs(dtw_logit),
        np.abs(svm_logit - dtw_logit),
        np.log(nearest + EPS),
        (
            np.argmax(svm_p, axis=1)
            == np.argmax(dtw_p, axis=1)
        ).astype(float),
    ])

    assert features.shape == (len(query), 5)
    assert np.isfinite(features).all()

    return features


def stacking_features(svm_p, dtw_p, reliability):

    return np.column_stack([
        safe_logit(svm_p[:, 1]),
        safe_logit(dtw_p[:, 1]),
        reliability,
    ])


def fit_adaptive(svm_p, dtw_p, reliability, y):
    """Fit a constrained, regularized mixture of experts."""

    scaler = StandardScaler()

    Z = scaler.fit_transform(reliability)

    Z = np.column_stack([
        np.ones(len(Z)), Z
    ])

    target = (y == 5).astype(float)

    s = svm_p[:, 1]
    d = dtw_p[:, 1]

    def objective(beta):

        # Restrict the DTW weight to [0.1, 0.9].
        w = 0.1 + 0.8 * expit(Z @ beta)

        p = np.clip(
            (1 - w) * s + w * d,
            EPS, 1 - EPS,
        )

        loss = -np.mean(
            target * np.log(p)
            + (1 - target) * np.log(1 - p)
        )

        penalty = ADAPTIVE_REG * np.sum(
            beta ** 2
        )

        return float(loss + penalty)

    result = minimize(
        objective,
        np.zeros(Z.shape[1]),
        method="L-BFGS-B",
        options={"maxiter": 300},
    )

    assert result.success, result.message
    assert np.isfinite(result.x).all()

    return scaler, result.x


def adaptive_predict(
    model, svm_p, dtw_p, reliability
):
    scaler, beta = model

    Z = scaler.transform(reliability)

    Z = np.column_stack([
        np.ones(len(Z)), Z
    ])

    weight = 0.1 + 0.8 * expit(Z @ beta)

    p5 = (
        (1 - weight) * svm_p[:, 1]
        + weight * dtw_p[:, 1]
    )

    assert np.all(weight >= 0.1)
    assert np.all(weight <= 0.9)

    return probability_matrix(p5), weight


def inner_predictions(
    S, D, train, qmap, rmap, y, groups
):
    """Generate meta-training features inside outer training data."""

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    svm_oof = np.full((len(train), 2), np.nan)
    dtw_oof = np.full((len(train), 2), np.nan)
    rel_oof = np.full((len(train), 5), np.nan)

    coverage = np.zeros(len(train), dtype=int)

    for inner_tr, inner_va in cv.split(
        train, y[train], groups[train]
    ):

        tr = train[inner_tr]
        va = train[inner_va]

        assert not (
            set(groups[tr]) & set(groups[va])
        )

        assert set(y[tr]) == {4, 5}
        assert set(y[va]) == {4, 5}

        svm = shape_svm(
            S[tr], y[tr], groups[tr]
        )

        assert np.array_equal(
            svm.classes_, PAIR
        )

        ps = checked_proba(
            svm.predict_proba(S[va]), len(va)
        )

        pd = checked_proba(
            calibrated_neighbor(
                D, tr, va,
                qmap, rmap, y, groups,
            ),
            len(va),
        )

        rel = reliability_features(
            ps, pd, D, va, tr,
            qmap, rmap, groups,
        )

        svm_oof[inner_va] = ps
        dtw_oof[inner_va] = pd
        rel_oof[inner_va] = rel

        coverage[inner_va] += 1

    assert np.all(coverage == 1)
    assert np.isfinite(svm_oof).all()
    assert np.isfinite(dtw_oof).all()
    assert np.isfinite(rel_oof).all()

    return svm_oof, dtw_oof, rel_oof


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

    meta = pandas.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert meta.sample_id.is_unique
    assert len(meta) == 1331
    assert len(set(groups)) == 80

    shape = np.load(
        OUTPUT / "features_v8/train_features.npz",
        allow_pickle=False,
    )

    sequence = np.load(
        OUTPUT / "features_v10/train_sequences.npz",
        allow_pickle=False,
    )

    for cache in [shape, sequence]:
        assert np.array_equal(
            ids, cache["sample_ids"]
        )
        assert np.isfinite(cache["X"]).all()

    S = shape["X"]
    X = sequence["X"]

    assert S.shape == (1331, 992)
    assert X.shape == (1331, 32, 19)

    refs = np.flatnonzero(np.isin(y, PAIR))
    query = np.arange(len(y))

    assert len(refs) == 472

    qmap = query.copy()
    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    print("=== ECHOGUARD V11 ADAPTIVE FUSION ===")
    print("Recordings:", len(y))
    print("Subjects:", len(set(groups)))
    print("Binary reference recordings:", len(refs))
    print("Meta-learning: NESTED GROUPED")

    _, D = build_matrices(X, query, refs)

    assert D.shape == (1331, 472)
    assert np.isfinite(D).all()

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        ids, original["sample_ids"]
    )

    alternative = pandas.read_csv(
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
        "v10_control",
        "v11_adaptive",
        "v11_stacking",
    ]

    fold_rows = []
    summary_rows = []
    weight_rows = []

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        cache = np.load(
            OUTPUT / "robustness_v10"
            / f"probabilities_{protocol}.npz",
            allow_pickle=False,
        )

        assert np.array_equal(
            ids, cache["sample_ids"]
        )
        assert np.array_equal(
            cache["general_classes"], LABELS
        )
        assert np.array_equal(
            cache["specialist_classes"], PAIR
        )

        general = cache["general"]

        old = checked_proba(
            cache["v8_specialist"], len(y)
        )

        v10 = checked_proba(
            cache["v10_specialist"], len(y)
        )

        assert general.shape == (len(y), 6)
        assert np.isfinite(general).all()
        assert np.allclose(general.sum(axis=1), 1)

        reference = pandas.read_csv(
            OUTPUT / "robustness_v10"
            / f"oof_{protocol}.csv"
        )

        assert reference.sample_id.is_unique
        assert set(reference.sample_id) == set(meta.sample_id)

        reference = (
            reference.set_index("sample_id")
            .loc[meta.sample_id]
        )

        for field in ["label", "subject_id", "site"]:
            assert np.array_equal(
                reference[field].to_numpy(),
                meta[field].to_numpy(),
            )

        # Verify frozen controls before experimentation.

        assert np.array_equal(
            refine(general, old, weight=0.5),
            reference.v8.to_numpy(),
        )

        assert np.array_equal(
            refine(general, v10, weight=0.5),
            reference.v10.to_numpy(),
        )

        outputs = {
            "v8_control": old.copy(),
            "v10_control": v10.copy(),
            "v11_adaptive": old.copy(),
            "v11_stacking": old.copy(),
        }

        gate = np.isin(
            LABELS[np.argmax(general, axis=1)],
            PAIR,
        )

        coverage = np.zeros(len(y), dtype=int)

        weights_oof = np.full(len(y), np.nan)

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[np.isin(y[tr], PAIR)]

            eligible = va[gate[va]]

            assert len(eligible) > 0

            assert not (
                set(groups[pair_tr])
                & set(groups[eligible])
            )

            print(
                f"\nFold/site: {fold}",
                flush=True,
            )

            print(
                "Generating nested meta-training predictions...",
                flush=True,
            )

            # Outer validation subjects are completely
            # excluded from the meta-training process.

            ps_inner, pd_inner, rel_inner = (
                inner_predictions(
                    S, D, pair_tr,
                    qmap, rmap, y, groups,
                )
            )

            adaptive = fit_adaptive(
                ps_inner,
                pd_inner,
                rel_inner,
                y[pair_tr],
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
                    ps_inner, pd_inner, rel_inner
                ),
                y[pair_tr],
            )

            assert np.array_equal(
                stack.classes_, PAIR
            )

            # Outer validation inference.
            # V8 SVM probabilities come from the
            # previously validated matching outer fold.

            ps = old[eligible]

            pd = checked_proba(
                calibrated_neighbor(
                    D, pair_tr, eligible,
                    qmap, rmap, y, groups,
                ),
                len(eligible),
            )

            # Reproduce V10's exact fixed blend.

            fixed = (ps + pd) / 2

            assert np.allclose(
                fixed,
                v10[eligible],
                atol=1e-7,
                rtol=1e-6,
            ), "V10 specialist reproduction failed"

            rel = reliability_features(
                ps, pd, D, eligible, pair_tr,
                qmap, rmap, groups,
            )

            p_adaptive, weights = adaptive_predict(
                adaptive, ps, pd, rel
            )

            p_stack = stack.predict_proba(
                stacking_features(ps, pd, rel)
            )

            outputs["v11_adaptive"][eligible] = (
                checked_proba(
                    p_adaptive, len(eligible)
                )
            )

            outputs["v11_stacking"][eligible] = (
                checked_proba(
                    p_stack, len(eligible)
                )
            )

            weights_oof[eligible] = weights
            coverage[va] += 1

            weight_rows.append({
                "protocol": protocol,
                "fold": fold,
                "eligible": len(eligible),
                "mean_dtw_weight": float(weights.mean()),
                "min_dtw_weight": float(weights.min()),
                "max_dtw_weight": float(weights.max()),
            })

            observed = np.unique(y[va])

            for name in candidates:

                pred = refine(
                    general[va],
                    outputs[name][va],
                    weight=0.5,
                )

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": float(score),
                })

                print(
                    f"{name}: F1={score:.6f}"
                )

            print(
                f"Mean DTW weight: {weights.mean():.4f}"
            )

            print(
                f"DTW weight range: "
                f"{weights.min():.4f}–{weights.max():.4f}"
            )

            print(
                f"Fold duration: "
                f"{time.perf_counter()-fold_start:.2f}s",
                flush=True,
            )

        assert np.all(coverage == 1)
        assert np.isfinite(weights_oof[gate]).all()
        assert np.isnan(weights_oof[~gate]).all()

        frame = meta.copy()

        for name in candidates:

            pred = refine(
                general, outputs[name], weight=0.5
            )

            frame[name] = pred

            assert np.array_equal(
                pred[~gate],
                reference.v8.to_numpy()[~gate],
            )

            scores = np.array([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ])

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            per_class = f1_score(
                y, pred,
                labels=LABELS,
                average=None,
                zero_division=0,
            )

            old_pred = reference.v10.to_numpy()

            summary_rows.append({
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
                "fall_recall": float(
                    cm[5, 5] / cm[5].sum()
                ),
                "corrected_vs_v10": int(np.sum(
                    (old_pred != y) & (pred == y)
                )),
                "new_errors_vs_v10": int(np.sum(
                    (old_pred == y) & (pred != y)
                )),
            })

        frame["adaptive_dtw_weight"] = weights_oof

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=PAIR,
            adaptive_dtw_weight=weights_oof,
            **outputs,
        )

    details = pandas.DataFrame(fold_rows)
    summary = pandas.DataFrame(summary_rows)
    weights = pandas.DataFrame(weight_rows)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    weights.to_csv(
        DEST / "adaptive_weights.csv", index=False
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking["original"]
        + ranking["alternative"]
    ) / 2

    ranking = ranking.sort_values(
        "grouped_average", ascending=False
    )

    print("\n=== V11 MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== FULL ROBUSTNESS COMPARISON ===")
    print(summary.to_string(index=False))

    print("\n=== UNSEEN-SITE COMPARISON ===")

    site_comparison = details[
        details.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    print(site_comparison.to_string())

    site_comparison.to_csv(
        DEST / "site_comparison.csv"
    )

    print("\n=== ADAPTIVE WEIGHT SUMMARY ===")

    print(
        weights.groupby("protocol")
        .mean_dtw_weight.agg(["mean", "min", "max"])
        .to_string()
    )

    print("\n=== FINAL VERIFICATION ===")
    print("V8 and V10 controls reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner subject leakage: 0")
    print("Meta-training: nested grouped predictions")
    print("Site ID used as predictive feature: No")
    print("Non-gated predictions changed: 0")
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )
    print("PASS: V11 adaptive fusion benchmark completed.")


if __name__ == "__main__":
    main()
