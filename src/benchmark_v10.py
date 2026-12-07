"""EchoGuard V10: subject-balanced elastic sequence matching."""

import time

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v7 import refine

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v10"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

SEED = 42
BAND = 6
WARP_PENALTY = 0.015
BATCH = 512


def distances(a, b):
    """Fixed and constrained elastic distances."""

    assert a.shape == b.shape

    n, steps, channels = a.shape

    cost = (
        np.sum(a * a, axis=2)[:, :, None]
        + np.sum(b * b, axis=2)[:, None, :]
        - 2 * np.matmul(a, b.transpose(0, 2, 1))
    )

    np.maximum(cost, 0, out=cost)

    fixed = np.diagonal(
        cost, axis1=1, axis2=2
    ).mean(axis=1)

    prev = np.full(
        (n, steps + 1),
        np.inf,
        dtype=np.float32,
    )

    prev[:, 0] = 0

    for i in range(1, steps + 1):

        cur = np.full_like(prev, np.inf)

        for j in range(
            max(1, i - BAND),
            min(steps, i + BAND) + 1,
        ):

            best = np.minimum(
                prev[:, j - 1],
                np.minimum(
                    prev[:, j] + WARP_PENALTY,
                    cur[:, j - 1] + WARP_PENALTY,
                ),
            )

            cur[:, j] = (
                cost[:, i - 1, j - 1] + best
            )

        prev = cur

    elastic = prev[:, steps] / steps

    assert np.isfinite(elastic).all()

    # The diagonal path is always admissible.
    assert np.all(elastic <= fixed + 1e-5)

    return fixed, elastic


def build_matrices(X, query, refs):

    shape = (len(query), len(refs))

    fixed = np.empty(shape, dtype=np.float32)
    elastic = np.empty(shape, dtype=np.float32)

    total = shape[0] * shape[1]

    print("Pairwise comparisons:", total)

    for start in range(0, total, BATCH):

        end = min(start + BATCH, total)

        positions = np.arange(start, end)

        qi = positions // len(refs)
        ri = positions % len(refs)

        a = X[query[qi]]
        b = X[refs[ri]]

        d0, d1 = distances(a, b)

        fixed[qi, ri] = d0
        elastic[qi, ri] = d1

        if (
            start == 0
            or start // BATCH % 100 == 0
            or end == total
        ):
            print(
                f"[{end}/{total}] distances",
                flush=True,
            )

    assert np.isfinite(fixed).all()
    assert np.isfinite(elastic).all()

    return fixed, elastic


def signature(D, query, train, qmap, rmap, y, groups):
    """Class distances from distinct reference subjects."""

    assert np.all(qmap[query] >= 0)
    assert np.all(rmap[train] >= 0)

    assert not (
        set(groups[query]) & set(groups[train])
    )

    subset = D[np.ix_(
        qmap[query], rmap[train]
    )]

    summaries = {}

    for label in PAIR:

        class_mask = y[train] == label

        subjects = np.unique(
            groups[train][class_mask]
        )

        assert len(subjects) >= 7

        # Each subject contributes at most one
        # nearest distance for this activity class.
        per_subject = np.column_stack([
            subset[:, (
                class_mask
                & (groups[train] == subject)
            )].min(axis=1)
            for subject in subjects
        ])

        ordered = np.sort(
            per_subject, axis=1
        )

        summaries[label] = np.column_stack([
            ordered[:, :k].mean(axis=1)
            for k in [1, 3, 7]
        ])

    # Positive values favor class 4 because its
    # reference distance is smaller.
    features = np.log(
        (summaries[5] + 1e-6)
        / (summaries[4] + 1e-6)
    )

    assert features.shape == (len(query), 3)
    assert np.isfinite(features).all()

    return features


def calibrated_neighbor(
    D, train, validation, qmap, rmap, y, groups
):
    """Learn probability mapping from inner grouped OOF distances."""

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    Z = np.full(
        (len(train), 3), np.nan
    )

    coverage = np.zeros(
        len(train), dtype=int
    )

    for inner_tr, inner_va in cv.split(
        train, y[train], groups[train]
    ):

        Z[inner_va] = signature(
            D,
            train[inner_va],
            train[inner_tr],
            qmap,
            rmap,
            y,
            groups,
        )

        coverage[inner_va] += 1

    assert np.all(coverage == 1)
    assert np.isfinite(Z).all()

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1,
            max_iter=1000,
            random_state=SEED,
        ),
    )

    model.fit(Z, y[train])

    assert np.array_equal(
        model.classes_, PAIR
    )

    Z_val = signature(
        D,
        validation,
        train,
        qmap,
        rmap,
        y,
        groups,
    )

    p = model.predict_proba(Z_val)

    assert np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1)

    return p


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

    sequence_cache = np.load(
        OUTPUT / "features_v10/train_sequences.npz",
        allow_pickle=False,
    )

    general_cache = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    for cache in [
        sequence_cache, general_cache
    ]:
        assert np.array_equal(
            ids, cache["sample_ids"]
        )

    assert np.array_equal(
        y, general_cache["labels"]
    )

    assert np.array_equal(
        general_cache["classes"], LABELS
    )

    X = sequence_cache["X"]

    assert X.shape == (1331, 32, 19)
    assert np.isfinite(X).all()

    general = general_cache[
        "equal_weight_ensemble"
    ]

    pair_mask = np.isin(y, PAIR)

    gate = np.isin(
        LABELS[np.argmax(general, axis=1)],
        PAIR,
    )

    # Only labeled pair recordings and predictions
    # eligible for original-fold refinement need
    # sequence comparisons.
    refs = np.flatnonzero(pair_mask)
    query = np.flatnonzero(pair_mask | gate)

    assert len(refs) == 472

    qmap = np.full(len(y), -1, dtype=int)
    rmap = np.full(len(y), -1, dtype=int)

    qmap[query] = np.arange(len(query))
    rmap[refs] = np.arange(len(refs))

    print("=== ECHOGUARD V10 ELASTIC MATCHING ===")
    print("Query recordings:", len(query))
    print("Reference recordings:", len(refs))

    D_fixed, D_dtw = build_matrices(
        X, query, refs
    )

    # Self-distance sanity checks.
    for D in [D_fixed, D_dtw]:
        assert np.max(
            D[qmap[refs], rmap[refs]]
        ) < 1e-5

    np.savez_compressed(
        DEST / "distance_matrices.npz",
        fixed=D_fixed,
        dtw=D_dtw,
        query_ids=ids[query],
        reference_ids=ids[refs],
    )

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

    protocols = {}

    for name, folds in [
        ("original", original),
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

    binary_rows = []
    full_rows = []

    for protocol, splits in protocols.items():

        print(f"\n=== PROTOCOL: {protocol} ===")

        old_cache = np.load(
            OUTPUT / "benchmark_v9"
            / f"oof_{protocol}.npz",
            allow_pickle=False,
        )

        assert np.array_equal(
            ids, old_cache["sample_ids"]
        )

        assert np.array_equal(
            old_cache["classes"], PAIR
        )

        old = old_cache["v8_control"]

        assert old.shape == (len(y), 2)
        assert np.isfinite(old).all()
        assert np.allclose(old.sum(axis=1), 1)

        # Keep V8 probabilities outside the evaluated
        # query subset; these are never changed.
        outputs = {
            "v8_control": old.copy(),
            "fixed_neighbor": old.copy(),
            "dtw_neighbor": old.copy(),
            "fixed_hybrid": old.copy(),
            "dtw_hybrid": old.copy(),
        }

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            pair_tr = tr[pair_mask[tr]]

            evaluated = va[qmap[va] >= 0]

            assert set(y[pair_tr]) == {4, 5}

            p_fixed = calibrated_neighbor(
                D_fixed,
                pair_tr,
                evaluated,
                qmap,
                rmap,
                y,
                groups,
            )

            p_dtw = calibrated_neighbor(
                D_dtw,
                pair_tr,
                evaluated,
                qmap,
                rmap,
                y,
                groups,
            )

            outputs["fixed_neighbor"][evaluated] = p_fixed

            outputs["dtw_neighbor"][evaluated] = p_dtw

            outputs["fixed_hybrid"][evaluated] = (
                old[evaluated] + p_fixed
            ) / 2

            outputs["dtw_hybrid"][evaluated] = (
                old[evaluated] + p_dtw
            ) / 2

            coverage[evaluated] += 1

            pair_va = va[pair_mask[va]]

            print(f"\nFold/site: {fold}")

            for name, p in outputs.items():

                pred = PAIR[
                    np.argmax(p[pair_va], axis=1)
                ]

                score = f1_score(
                    y[pair_va],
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

        assert np.all(coverage[query] == 1)
        assert np.all(coverage[qmap < 0] == 0)

        np.savez_compressed(
            DEST / f"oof_{protocol}.npz",
            sample_ids=ids,
            classes=PAIR,
            evaluated_mask=qmap >= 0,
            **outputs,
        )

        if protocol == "original":

            assert np.all(coverage[gate] == 1)

            for name, p in outputs.items():

                pred = refine(
                    general, p, weight=0.5
                )

                scores = [
                    f1_score(
                        y[va],
                        pred[va],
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
                    "mean_macro_f1": float(
                        np.mean(scores)
                    ),
                    "std_macro_f1": float(
                        np.std(scores, ddof=1)
                    ),
                    "pair_errors": int(
                        cm[3, 4] + cm[4, 3]
                    ),
                    "total_errors": int(
                        np.sum(y != pred)
                    ),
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

    print("\n=== BINARY SPECIALIST COMPARISON ===")

    print(summary.pivot(
        index="model",
        columns="protocol",
        values="mean",
    ).to_string())

    ranking = pd.DataFrame(full_rows).sort_values(
        "mean_macro_f1", ascending=False
    )

    control = ranking.loc[
        ranking.model == "v8_control"
    ].iloc[0]

    assert abs(
        control.mean_macro_f1 - 0.939920
    ) < 1e-5

    ranking.to_csv(
        DEST / "full_model_comparison.csv",
        index=False,
    )

    print("\n=== FULL SIX-CLASS COMPARISON ===")
    print(ranking.to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner subject leakage: 0")
    print("Distinct-subject reference balancing: YES")
    print("Test data accessed: No")

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V10 benchmark completed.")


if __name__ == "__main__":
    main()
