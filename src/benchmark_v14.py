"""EchoGuard V14: PSD-corrected elastic similarity learning."""

import time
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v10 import build_matrices
from src.benchmark_v13 import soft_hierarchy

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v14"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 42
C = 3.0
CALIBRATION_C = 10.0
EPS = 1e-10

KERNELS = [
    "fixed",
    "elastic",
    "shape_elastic",
]


def macro(y, pred, labels=LABELS):
    return f1_score(
        y, pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


def similarity(train_dist, query_dist, groups):
    """Training-only median distance scaling."""

    different_subject = (
        groups[:, None] != groups[None, :]
    )

    valid = (
        different_subject
        & np.isfinite(train_dist)
        & (train_dist > EPS)
    )

    assert valid.any()

    scale = float(
        np.median(train_dist[valid])
    )

    assert scale > EPS

    return (
        np.exp(-train_dist / scale),
        np.exp(-query_dist / scale),
    )


def distance_kernel(D, tr, va, rmap, groups):

    assert np.all(rmap[tr] >= 0)

    train_dist = D[np.ix_(
        tr, rmap[tr]
    )].astype(np.float64)

    query_dist = D[np.ix_(
        va, rmap[tr]
    )].astype(np.float64)

    # Account for small numerical asymmetries.
    train_dist = (
        train_dist + train_dist.T
    ) / 2

    np.fill_diagonal(train_dist, 0)

    return similarity(
        train_dist,
        query_dist,
        groups[tr],
    )


def shape_kernel(S, tr, va, groups):

    scaler = StandardScaler()

    a = scaler.fit_transform(S[tr])
    b = scaler.transform(S[va])

    a = a.astype(np.float64)
    b = b.astype(np.float64)

    d_train = euclidean_distances(
        a, a, squared=True
    )

    d_query = euclidean_distances(
        b, a, squared=True
    )

    return similarity(
        d_train, d_query, groups[tr]
    )


def positive_embedding(K, Q):
    """Positive eigenspace and out-of-sample projection."""

    assert K.shape[0] == K.shape[1]
    assert Q.shape[1] == K.shape[0]

    K = (K + K.T) / 2

    eigenvalues, vectors = np.linalg.eigh(K)

    negative_mass = (
        np.abs(
            eigenvalues[eigenvalues < 0]
        ).sum()
        / max(np.abs(eigenvalues).sum(), EPS)
    )

    threshold = max(
        EPS,
        eigenvalues.max() * 1e-8,
    )

    keep = eigenvalues > threshold

    assert keep.any()

    values = eigenvalues[keep]
    U = vectors[:, keep]

    root = np.sqrt(values)

    Z_train = U * root[None, :]

    Z_query = (
        Q @ U
    ) / root[None, :]

    assert np.isfinite(Z_train).all()
    assert np.isfinite(Z_query).all()

    # Reprojecting the training kernel must
    # reproduce its retained eigenspace.
    assert np.allclose(
        (K @ U) / root[None, :],
        Z_train,
        atol=1e-6,
        rtol=1e-5,
    )

    return (
        Z_train,
        Z_query,
        float(negative_mass),
        int(keep.sum()),
    )


def kernel_scores(
    S, D_fixed, D_dtw,
    tr, va, rmap, y, groups,
):
    """Fit all kernel models on permitted subjects only."""

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    assert set(y[tr]) == {4, 5}

    kf, qf = distance_kernel(
        D_fixed, tr, va, rmap, groups
    )

    kd, qd = distance_kernel(
        D_dtw, tr, va, rmap, groups
    )

    ks, qs = shape_kernel(
        S, tr, va, groups
    )

    matrices = {
        "fixed": (kf, qf),
        "elastic": (kd, qd),
        "shape_elastic": (
            (ks + kd) / 2,
            (qs + qd) / 2,
        ),
    }

    scores = {}
    diagnostics = {}

    for name, (K, Q) in matrices.items():

        a, b, negative_mass, rank = (
            positive_embedding(K, Q)
        )

        # Linear SVM in the explicit feature space
        # is equivalent to using the corrected kernel.
        model = SVC(
            kernel="linear",
            C=C,
        )

        model.fit(a, y[tr])

        assert np.array_equal(
            model.classes_, PAIR
        )

        score = model.decision_function(b)

        assert score.shape == (len(va),)
        assert np.isfinite(score).all()

        scores[name] = score

        diagnostics[name] = {
            "negative_spectral_mass": negative_mass,
            "retained_rank": rank,
        }

    return scores, diagnostics


def calibrated_kernels(
    S, D_fixed, D_dtw,
    train, validation, rmap, y, groups,
):
    """Calibrate with inner subject-independent scores."""

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    inner = {
        name: np.full(len(train), np.nan)
        for name in KERNELS
    }

    coverage = np.zeros(len(train), dtype=int)

    for it, iv in cv.split(
        train, y[train], groups[train]
    ):

        tr = train[it]
        va = train[iv]

        scores, _ = kernel_scores(
            S, D_fixed, D_dtw,
            tr, va, rmap, y, groups,
        )

        for name in KERNELS:
            inner[name][iv] = scores[name]

        coverage[iv] += 1

    assert np.all(coverage == 1)

    outer, diagnostics = kernel_scores(
        S, D_fixed, D_dtw,
        train, validation,
        rmap, y, groups,
    )

    probabilities = {}

    for name in KERNELS:

        assert np.isfinite(inner[name]).all()

        calibrator = LogisticRegression(
            C=CALIBRATION_C,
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

        p = calibrator.predict_proba(
            outer[name].reshape(-1, 1)
        )

        assert np.isfinite(p).all()
        assert np.allclose(p.sum(axis=1), 1)

        probabilities[name] = p

    return probabilities, diagnostics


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

    assert np.array_equal(original["labels"], y)

    S = shape["X"]
    X = sequence["X"]

    assert S.shape == (1331, 992)
    assert X.shape == (1331, 32, 19)

    assert np.isfinite(S).all()
    assert np.isfinite(X).all()

    pair_mask = np.isin(y, PAIR)
    refs = np.flatnonzero(pair_mask)
    query = np.arange(len(y))

    assert len(refs) == 472

    rmap = np.full(len(y), -1, dtype=int)
    rmap[refs] = np.arange(len(refs))

    print("=== ECHOGUARD V14 ELASTIC KERNELS ===")

    D_fixed, D_dtw = build_matrices(
        X, query, refs
    )

    assert D_fixed.shape == (1331, 472)
    assert D_dtw.shape == (1331, 472)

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

    for protocol, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        assert set(folds) == set(range(1, 6))

        protocols[protocol] = [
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

    candidates = [
        "v13_control",
        "v14_fixed",
        "v14_elastic",
        "v14_shape_elastic",
        "v14_fixed_hybrid",
        "v14_elastic_hybrid",
        "v14_shape_elastic_hybrid",
    ]

    fold_rows = []
    summary_rows = []
    binary_rows = []
    spectral_rows = []

    for protocol, splits in protocols.items():

        print(f"\n=== PROTOCOL: {protocol} ===")

        cache = np.load(
            OUTPUT / "benchmark_v13"
            / f"probabilities_{protocol}.npz",
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], ids
        )

        assert np.array_equal(
            cache["general_classes"], LABELS
        )

        assert np.array_equal(
            cache["specialist_classes"], PAIR
        )

        general = cache["general_fused"]
        stack = cache["specialist_all"]

        assert np.isfinite(general).all()
        assert np.isfinite(stack).all()
        assert np.allclose(general.sum(axis=1), 1)
        assert np.allclose(stack.sum(axis=1), 1)

        reference = pd.read_csv(
            OUTPUT / "benchmark_v13"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        for field in ["label", "subject_id", "site"]:

            assert np.array_equal(
                reference[field].to_numpy(),
                meta[field].to_numpy(),
            )

        reference_pred = reference.v13_full_soft.to_numpy()

        control = LABELS[np.argmax(
            soft_hierarchy(general, stack),
            axis=1,
        )]

        assert np.array_equal(
            control, reference_pred
        )

        outputs = {
            name: np.full((len(y), 2), np.nan)
            for name in candidates
        }

        outputs["v13_control"] = stack.copy()

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            print(f"\nFold/site: {fold}", flush=True)

            probs, diagnostics = calibrated_kernels(
                S, D_fixed, D_dtw,
                pair_tr, va, rmap, y, groups,
            )

            for name in KERNELS:

                outputs[f"v14_{name}"][va] = probs[name]

                outputs[f"v14_{name}_hybrid"][va] = (
                    stack[va] + probs[name]
                ) / 2

                spectral_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "kernel": name,
                    **diagnostics[name],
                })

                print(
                    f"{name}: "
                    f"rank={diagnostics[name]['retained_rank']}, "
                    f"negative mass="
                    f"{diagnostics[name]['negative_spectral_mass']:.6f}"
                )

            observed = np.unique(y[va])
            binary_mask = pair_mask[va]

            for name in candidates:

                p = outputs[name][va]

                assert np.isfinite(p).all()
                assert np.allclose(p.sum(axis=1), 1)

                pred = LABELS[np.argmax(
                    soft_hierarchy(general[va], p),
                    axis=1,
                )]

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": float(score),
                })

                binary_pred = PAIR[np.argmax(
                    p[binary_mask], axis=1
                )]

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "binary_f1": float(macro(
                        y[va][binary_mask],
                        binary_pred,
                        PAIR,
                    )),
                })

                print(f"{name}: F1={score:.6f}")

            coverage[va] += 1

            print(
                f"Fold duration: "
                f"{time.perf_counter()-fold_start:.2f}s",
                flush=True,
            )

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name, p in outputs.items():

            assert np.isfinite(p).all()

            pred = LABELS[np.argmax(
                soft_hierarchy(general, p),
                axis=1,
            )]

            frame[name] = pred

            scores = np.array([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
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
                "fall_recall": float(
                    cm[5, 5] / cm[5].sum()
                ),
                "false_falls": int(
                    np.sum((y != 6) & (pred == 6))
                ),
                "corrected_vs_v13": int(np.sum(
                    (reference_pred != y)
                    & (pred == y)
                )),
                "new_errors_vs_v13": int(np.sum(
                    (reference_pred == y)
                    & (pred != y)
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
    spectral = pd.DataFrame(spectral_rows)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    binary.to_csv(
        DEST / "binary_metrics.csv", index=False
    )

    spectral.to_csv(
        DEST / "kernel_diagnostics.csv", index=False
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

    print("\n=== V14 KERNEL DIAGNOSTICS ===")

    print(
        spectral.groupby("kernel")[
            ["negative_spectral_mass", "retained_rank"]
        ].mean().to_string()
    )

    print("\n=== BINARY SPECIALIST COMPARISON ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V14 MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== FULL ROBUSTNESS COMPARISON ===")
    print(summary.to_string(index=False))

    sites_comparison = details[
        details.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    sites_comparison.to_csv(
        DEST / "site_comparison.csv"
    )

    print("\n=== UNSEEN-SITE COMPARISON ===")
    print(sites_comparison.to_string())

    print("\n=== FINAL VERIFICATION ===")
    print("V13 reference reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner subject leakage: 0")
    print("Kernel scaling: training folds only")
    print("Kernel eigenspace: training folds only")
    print("Probability calibration: grouped inner folds")
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V14 elastic kernel benchmark completed.")


if __name__ == "__main__":
    main()
