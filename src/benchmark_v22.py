"""EchoGuard V22: subject-contrastive kernel learning."""

import time
import numpy as np
import pandas as pd

from scipy.linalg import solve

from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v17 import feature_distances
from src.benchmark_v13 import soft_hierarchy

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v22"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 42
RIDGE = 1.0
GAMMA = 1.0

EXPERTS = [
    "shape_ridge",
    "shape_contrast",
    "joint_ridge",
    "joint_contrast",
]


def macro(y, pred, labels=LABELS):
    return f1_score(
        y, pred, labels=labels,
        average="macro",
        zero_division=0,
    )


def check(p, n, k):
    assert p.shape == (n, k)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)
    return p


def contrast_matrix(y, groups):
    """Construct balanced within-subject constraints."""

    rows = []
    targets = []

    subjects = np.unique(groups)
    valid_subjects = 0

    for subject in subjects:

        picking = np.flatnonzero(
            (groups == subject) & (y == 4)
        )

        drinking = np.flatnonzero(
            (groups == subject) & (y == 5)
        )

        count = len(picking) * len(drinking)

        if count == 0:
            continue

        valid_subjects += 1

        weight = 1.0 / np.sqrt(count)

        for i in picking:
            for j in drinking:

                row = np.zeros(len(y))
                row[i] = -weight
                row[j] = weight

                rows.append(row)
                targets.append(weight)

    assert valid_subjects > 0

    L = np.asarray(rows, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)

    # Normalize total constraint weight.
    scale = np.sqrt(
        len(y) / valid_subjects
    )

    L *= scale
    target *= scale

    assert np.allclose(
        L.sum(axis=1), 0
    )

    assert np.isfinite(L).all()

    return L, target


def ridge_score(K, Q, y):
    """Ordinary kernel ridge matched control."""

    target = np.where(
        y == 5, 0.5, -0.5
    )

    system = (
        K + RIDGE * np.eye(len(y))
    )

    alpha = solve(
        system,
        target,
        assume_a="pos",
    )

    return Q @ alpha


def contrast_score(K, Q, y, groups):
    """Kernel regression on activity differences."""

    L, target = contrast_matrix(
        y, groups
    )

    cross = L @ K

    contrast_kernel = cross @ L.T

    contrast_kernel = (
        contrast_kernel
        + contrast_kernel.T
    ) / 2

    system = (
        contrast_kernel
        + RIDGE * np.eye(len(L))
    )

    beta = solve(
        system,
        target,
        assume_a="pos",
    )

    alpha = L.T @ beta

    # Each query is classified independently.
    return Q @ alpha


def decision_scores(S, T, tr, va, y, groups):

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    assert set(y[tr]) == {4, 5}

    ds, qs = feature_distances(
        S, tr, va, groups,
        standardize=True,
    )

    dt, qt = feature_distances(
        T, tr, va, groups,
        standardize=False,
    )

    ks = np.exp(-GAMMA * ds)
    kqs = np.exp(-GAMMA * qs)

    kt = np.exp(-GAMMA * dt)
    kqt = np.exp(-GAMMA * qt)

    kernels = {
        "shape": (ks, kqs),
        "joint": (
            (ks + kt) / 2,
            (kqs + kqt) / 2,
        ),
    }

    scores = {}

    for name, (K, Q) in kernels.items():

        K = (K + K.T) / 2

        scores[f"{name}_ridge"] = ridge_score(
            K, Q, y[tr]
        )

        scores[f"{name}_contrast"] = contrast_score(
            K, Q, y[tr], groups[tr]
        )

    for score in scores.values():
        assert score.shape == (len(va),)
        assert np.isfinite(score).all()

    return scores


def calibrated_contrasts(
    S, T, train, validation, y, groups
):

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    inner = {
        name: np.full(len(train), np.nan)
        for name in EXPERTS
    }

    coverage = np.zeros(len(train), dtype=int)

    for it, iv in cv.split(
        train, y[train], groups[train]
    ):

        scores = decision_scores(
            S, T,
            train[it], train[iv],
            y, groups,
        )

        for name in EXPERTS:
            inner[name][iv] = scores[name]

        coverage[iv] += 1

    assert np.all(coverage == 1)

    outer = decision_scores(
        S, T, train, validation,
        y, groups,
    )

    probs = {}

    for name in EXPERTS:

        assert np.isfinite(inner[name]).all()

        calibrator = LogisticRegression(
            C=10.0,
            max_iter=2000,
            random_state=SEED,
        )

        calibrator.fit(
            inner[name].reshape(-1, 1),
            y[train],
        )

        assert np.array_equal(
            calibrator.classes_, PAIR
        )

        probs[name] = check(
            calibrator.predict_proba(
                outer[name].reshape(-1, 1)
            ),
            len(validation), 2,
        )

    return probs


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
    assert len(np.unique(groups)) == 80

    pair_mask = np.isin(y, PAIR)

    def load_cache(relative):

        cache = np.load(
            OUTPUT / relative,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], ids
        )

        return cache

    S = load_cache(
        "features_v8/train_features.npz"
    )["X"]

    T = load_cache(
        "features_v10/train_sequences.npz"
    )["X"].reshape(len(y), -1)

    assert S.shape == (1331, 992)
    assert T.shape == (1331, 608)

    assert np.isfinite(S).all()
    assert np.isfinite(T).all()

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv"
    ).set_index("sample_id").loc[meta.sample_id]

    for field in ["label", "subject_id", "site"]:
        assert np.array_equal(
            alternative[field].to_numpy(),
            meta[field].to_numpy(),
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
        "v18_control",
        "v22_shape_ridge",
        "v22_shape_contrast",
        "v22_joint_ridge",
        "v22_joint_contrast",
        "v22_contrast_ensemble",
        "v22_ridge_hybrid",
        "v22_contrast_hybrid",
        "v22_contrast_hybrid_50",
    ]

    fold_rows = []
    summary_rows = []
    binary_rows = []

    print("=== ECHOGUARD V22 SUBJECT CONTRASTS ===")
    print("Training subjects:", len(np.unique(groups)))
    print("Pair recordings:", pair_mask.sum())
    print("Ridge regularization:", RIDGE)

    L, _ = contrast_matrix(
        y[pair_mask], groups[pair_mask]
    )

    print("Available within-subject pairs:", len(L))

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
            v13["specialist_classes"], PAIR
        )
        assert np.array_equal(
            v18["classes"], PAIR
        )

        general = check(
            v13["general_fused"], len(y), 6
        )

        s13 = check(
            v13["specialist_all"], len(y), 2
        )

        s18 = check(
            v18["v18_orientation_hybrid"],
            len(y), 2,
        )

        ref13 = pd.read_csv(
            OUTPUT / "benchmark_v13"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        ref18 = pd.read_csv(
            OUTPUT / "benchmark_v18"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        for ref in [ref13, ref18]:

            for field in ["label", "subject_id", "site"]:

                assert np.array_equal(
                    ref[field].to_numpy(),
                    meta[field].to_numpy(),
                )

        assert np.array_equal(
            predict(general, s13),
            ref13.v13_full_soft.to_numpy(),
        )

        old = predict(general, s18)

        assert np.array_equal(
            old,
            ref18.v18_orientation_hybrid.to_numpy(),
        )

        outputs = {
            name: np.full((len(y), 2), np.nan)
            for name in names
        }

        outputs["v13_control"] = s13.copy()
        outputs["v18_control"] = s18.copy()

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            print(f"\nFold/site: {fold}", flush=True)

            probs = calibrated_contrasts(
                S, T, pair_tr, va, y, groups
            )

            for name in EXPERTS:

                outputs[f"v22_{name}"][va] = (
                    probs[name]
                )

            ridge = (
                probs["shape_ridge"]
                + probs["joint_ridge"]
            ) / 2

            contrast = (
                probs["shape_contrast"]
                + probs["joint_contrast"]
            ) / 2

            outputs["v22_contrast_ensemble"][va] = (
                contrast
            )

            outputs["v22_ridge_hybrid"][va] = (
                0.75 * s18[va]
                + 0.25 * ridge
            )

            outputs["v22_contrast_hybrid"][va] = (
                0.75 * s18[va]
                + 0.25 * contrast
            )

            outputs["v22_contrast_hybrid_50"][va] = (
                0.50 * s18[va]
                + 0.50 * contrast
            )

            observed = np.unique(y[va])
            binary = pair_mask[va]

            for name in names:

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

            coverage[va] += 1

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name, p in outputs.items():

            p = check(p, len(y), 2)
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
                "picking_recall": (
                    cm[3, 3] / cm[3].sum()
                ),
                "drinking_recall": (
                    cm[4, 4] / cm[4].sum()
                ),
                "pair_errors": pair_errors,
                "other_errors": errors - pair_errors,
                "total_errors": errors,
                "fall_recall": (
                    cm[5, 5] / cm[5].sum()
                ),
                "false_falls": int(np.sum(
                    (y != 6) & (pred == 6)
                )),
                "corrected_vs_v18": int(np.sum(
                    (old != y) & (pred == y)
                )),
                "new_errors_vs_v18": int(np.sum(
                    (old == y) & (pred != y)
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
        ranking.original + ranking.alternative
    ) / 2

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(DEST / "model_ranking.csv")

    print("\n=== V22 BINARY DIAGNOSTICS ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V22 MODEL RANKING ===")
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
    print("V13 and V18 controls reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner subject leakage: 0")
    print("Contrast pairs: labeled training subjects only")
    print("Subject identity required at inference: No")
    print("Fresh validation caches accessed: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V22 contrastive benchmark completed.")


if __name__ == "__main__":
    main()
