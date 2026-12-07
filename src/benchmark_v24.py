"""EchoGuard V24: discriminative local motion prototypes."""

import time
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v18 import motion_views
from src.benchmark_v22 import macro, check, predict

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v24"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 42
LENGTHS = (6, 12)

PROTOTYPES_PER_CLASS = 12
CANDIDATES_PER_SUBJECT = 2

EXPERTS = [
    "local",
    "local_shape",
]


def windows(X, length):

    W = np.lib.stride_tricks.sliding_window_view(
        X,
        window_shape=length,
        axis=1,
    )

    W = W.reshape(
        X.shape[0],
        X.shape[1] - length + 1,
        -1,
    )

    return np.ascontiguousarray(
        W, dtype=np.float32
    )


def prototype_candidates(W, y, groups):

    rng = np.random.default_rng(SEED)

    candidates = []
    owners = []
    classes = []

    for subject in np.unique(groups):

        for label in PAIR:

            indices = np.flatnonzero(
                (groups == subject) & (y == label)
            )

            if not len(indices):
                continue

            for _ in range(CANDIDATES_PER_SUBJECT):

                recording = rng.choice(indices)

                start = rng.integers(
                    W.shape[1]
                )

                candidates.append(
                    W[recording, start]
                )

                owners.append(subject)
                classes.append(label)

    return (
        np.asarray(candidates, dtype=np.float32),
        np.asarray(owners),
        np.asarray(classes),
    )


def minimum_distances(W, prototypes, length):

    n, n_windows, dimensions = W.shape

    flat = W.reshape(-1, dimensions)

    result = np.empty(
        (n, len(prototypes)),
        dtype=np.float32,
    )

    # Batch to limit peak memory use.
    for lo in range(0, len(prototypes), 32):

        hi = min(lo + 32, len(prototypes))

        D = euclidean_distances(
            flat,
            prototypes[lo:hi],
            squared=True,
        )

        D = np.maximum(D, 0)

        D = D.reshape(
            n, n_windows, hi-lo
        )

        result[:, lo:hi] = np.sqrt(
            D.min(axis=1) / length
        )

    assert np.isfinite(result).all()

    return result


def select_prototypes(W, y, groups, length):

    prototypes, owners, classes = (
        prototype_candidates(W, y, groups)
    )

    D = minimum_distances(
        W, prototypes, length
    )

    subjects = np.unique(groups)

    # Subject-level class averages prevent
    # subjects with more recordings dominating
    # prototype selection.

    means = {}

    for label in PAIR:

        rows = []
        valid_subjects = []

        for subject in subjects:

            mask = (
                (groups == subject)
                & (y == label)
            )

            if mask.any():

                rows.append(
                    D[mask].mean(axis=0)
                )

                valid_subjects.append(subject)

        means[label] = (
            np.asarray(rows),
            np.asarray(valid_subjects),
        )

    scores = np.zeros(len(prototypes))

    for j in range(len(prototypes)):

        a, ga = means[4]
        b, gb = means[5]

        # Exclude the prototype's own subject
        # when measuring its discrimination.

        picking = a[ga != owners[j], j]
        drinking = b[gb != owners[j], j]

        assert len(picking) > 0
        assert len(drinking) > 0

        scale = np.sqrt(
            0.5 * (
                picking.var()
                + drinking.var()
            )
        ) + 1e-8

        effect = (
            drinking.mean()
            - picking.mean()
        ) / scale

        scores[j] = (
            effect if classes[j] == 4
            else -effect
        )

    selected = []

    for label in PAIR:

        indices = np.flatnonzero(
            classes == label
        )

        ordered = indices[
            np.argsort(
                -scores[indices],
                kind="stable",
            )
        ]

        used_subjects = set()
        chosen = []

        for j in ordered:

            if owners[j] in used_subjects:
                continue

            chosen.append(j)
            used_subjects.add(owners[j])

            if len(chosen) == PROTOTYPES_PER_CLASS:
                break

        assert len(chosen) == PROTOTYPES_PER_CLASS

        selected.extend(chosen)

    selected = np.asarray(selected)

    return (
        prototypes[selected],
        D[:, selected],
    )


def local_features(views, tr, va, y, groups):

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    train_blocks = []
    validation_blocks = []

    for name in ["original", "invariant"]:

        for length in LENGTHS:

            A = windows(
                views[name][tr],
                length,
            )

            B = windows(
                views[name][va],
                length,
            )

            prototypes, train_D = select_prototypes(
                A,
                y[tr],
                groups[tr],
                length,
            )

            val_D = minimum_distances(
                B,
                prototypes,
                length,
            )

            train_blocks.append(train_D)
            validation_blocks.append(val_D)

    a = np.column_stack(train_blocks)
    b = np.column_stack(validation_blocks)

    assert a.shape == (len(tr), 96)
    assert b.shape == (len(va), 96)

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    return a, b


def decision_scores(views, S, tr, va, y, groups):

    assert set(y[tr]) == {4, 5}

    a, b = local_features(
        views, tr, va, y, groups
    )

    matrices = {
        "local": (a, b),
        "local_shape": (
            np.column_stack([a, S[tr]]),
            np.column_stack([b, S[va]]),
        ),
    }

    scores = {}

    for name, (train_X, val_X) in matrices.items():

        model = make_pipeline(
            StandardScaler(),
            SVC(
                C=3.0,
                kernel="rbf",
                gamma="scale",
            ),
        )

        model.fit(train_X, y[tr])

        assert np.array_equal(
            model.classes_, PAIR
        )

        scores[name] = (
            model.decision_function(val_X)
        )

        assert np.isfinite(scores[name]).all()

    return scores


def calibrated_local(views, S, train, validation, y, groups):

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
            views, S,
            train[it], train[iv],
            y, groups,
        )

        for name in EXPERTS:
            inner[name][iv] = scores[name]

        coverage[iv] += 1

    assert np.all(coverage == 1)

    outer = decision_scores(
        views, S,
        train, validation,
        y, groups,
    )

    probabilities = {}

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

        probabilities[name] = check(
            calibrator.predict_proba(
                outer[name].reshape(-1, 1)
            ),
            len(validation), 2,
        )

    return probabilities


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

    X = load_cache(
        "features_v10/train_sequences.npz"
    )["X"]

    S = load_cache(
        "features_v8/train_features.npz"
    )["X"]

    assert X.shape == (1331, 32, 19)
    assert S.shape == (1331, 992)
    assert np.isfinite(X).all()
    assert np.isfinite(S).all()

    views = motion_views(X)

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

    names = [
        "v13_control",
        "v18_control",
        "v24_local",
        "v24_local_shape",
        "v24_local_hybrid",
        "v24_joint_hybrid",
        "v24_local_hybrid_50",
    ]

    fold_rows = []
    summary_rows = []
    binary_rows = []

    print("=== ECHOGUARD V24 LOCAL MOTION PATTERNS ===")
    print("Subsequence lengths:", LENGTHS)
    print("Prototypes per class:", PROTOTYPES_PER_CLASS)
    print("Local features per recording: 96")
    print("Temporal views: original, invariant")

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

        for version, column, specialist in [
            ("v13", "v13_full_soft", s13),
            ("v18", "v18_orientation_hybrid", s18),
        ]:

            ref = pd.read_csv(
                OUTPUT / f"benchmark_{version}"
                / f"oof_{protocol}.csv"
            ).set_index("sample_id").loc[meta.sample_id]

            for field in [
                "label", "subject_id", "site"
            ]:

                assert np.array_equal(
                    ref[field].to_numpy(),
                    meta[field].to_numpy(),
                )

            assert np.array_equal(
                predict(general, specialist),
                ref[column].to_numpy(),
            )

        old = predict(general, s18)

        outputs = {
            name: np.full((len(y), 2), np.nan)
            for name in names
        }

        outputs["v13_control"] = s13.copy()
        outputs["v18_control"] = s18.copy()

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            print(f"\nFold/site: {fold}", flush=True)

            probs = calibrated_local(
                views, S,
                pair_tr, va,
                y, groups,
            )

            local = probs["local"]
            joint = probs["local_shape"]

            outputs["v24_local"][va] = local
            outputs["v24_local_shape"][va] = joint

            outputs["v24_local_hybrid"][va] = (
                0.75 * s18[va] + 0.25 * local
            )

            outputs["v24_joint_hybrid"][va] = (
                0.75 * s18[va] + 0.25 * joint
            )

            outputs["v24_local_hybrid_50"][va] = (
                0.50 * s18[va] + 0.50 * local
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

            print(
                f"Fold duration: "
                f"{time.perf_counter()-fold_start:.2f}s",
                flush=True,
            )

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
            pair_errors = int(cm[3, 4]+cm[4, 3])

            summary_rows.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "picking_recall": cm[3, 3]/cm[3].sum(),
                "drinking_recall": cm[4, 4]/cm[4].sum(),
                "pair_errors": pair_errors,
                "other_errors": errors-pair_errors,
                "total_errors": errors,
                "fall_recall": cm[5, 5]/cm[5].sum(),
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

    print("\n=== V24 BINARY DIAGNOSTICS ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V24 MODEL RANKING ===")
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
        DEST / "site_comparison.csv",
    )

    print("\n=== UNSEEN-SITE COMPARISON ===")
    print(site_comparison.to_string())

    print("\n=== FINAL VERIFICATION ===")
    print("V13 and V18 references reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner subject leakage: 0")
    print("Prototype selection: training folds only")
    print("Prototype scoring excludes source subject")
    print("Inference subject identity required: No")
    print("Fresh validation caches accessed: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V24 local motion benchmark completed.")


if __name__ == "__main__":
    main()
