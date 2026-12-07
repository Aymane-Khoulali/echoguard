"""EchoGuard: held-out global and local feature explanations."""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score

from src.features_v2 import ROOT, DATA
from src.benchmark_v4 import extra_trees, catboost, lightgbm
from src.benchmark_v7 import refine
from src.benchmark_v8 import shape_svm

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "explainability_v2"

SEED = 42
REPEATS = 5
LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

ACTIVITIES = {
    1: "Walking",
    2: "Sitting down",
    3: "Standing up",
    4: "Picking up an object",
    5: "Drinking",
    6: "Falling forward",
}


def macro_f1(y, pred):
    return f1_score(
        y, pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )


def fit_models(X, S, y, groups):
    general_models = [
        extra_trees(),
        catboost(5),
        lightgbm(),
    ]

    for model in general_models:
        model.fit(X, y)
        assert np.array_equal(model.classes_, LABELS)

    pair = np.isin(y, PAIR)

    specialist = shape_svm(
        S[pair], y[pair], groups[pair]
    )

    assert np.array_equal(specialist.classes_, PAIR)

    return general_models, specialist


def predict(models, X, S):
    general_models, specialist = models

    general = np.mean([
        model.predict_proba(X)
        for model in general_models
    ], axis=0)

    binary = specialist.predict_proba(S)

    assert np.allclose(general.sum(axis=1), 1)
    assert np.allclose(binary.sum(axis=1), 1)

    pred = refine(general, binary, weight=0.5)

    return pred, general, binary


def class_support(general, binary):
    """Probability-mass redistribution for explanation.

    This is a diagnostic support measure. The actual
    classifier prediction is always obtained via refine().
    """

    support = general.copy()

    gate = np.isin(
        LABELS[np.argmax(general, axis=1)],
        PAIR,
    )

    pair_mass = general[:, 3:5].sum(
        axis=1, keepdims=True
    )

    support[gate, 3:5] = (
        0.5 * general[gate, 3:5]
        + 0.5 * pair_mass[gate] * binary[gate]
    )

    return support


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()

    caches = [
        np.load(OUTPUT / path, allow_pickle=False)
        for path in [
            "validation_v1/baseline_train_features.npz",
            "features_v2/train_features.npz",
            "features_v3/train_features.npz",
            "features_v8/train_features.npz",
        ]
    ]

    for cache in caches:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.isfinite(cache["X"]).all()

    assert np.array_equal(caches[0]["y"], y)

    X0, X2, X3, S = [cache["X"] for cache in caches]

    X = np.column_stack([X0, X2, X3])

    assert X.shape == (1331, 766)
    assert S.shape == (1331, 992)

    names3 = caches[2]["feature_names"].astype(str)
    names8 = caches[3]["feature_names"].astype(str)

    offset = X0.shape[1] + X2.shape[1]

    # Each feature belongs to exactly one primary block.
    blocks = {
        "Baseline spectral bands": (
            "general", np.arange(16)
        ),
        "V2 physical descriptors": (
            "general", np.arange(16, offset)
        ),
    }

    descriptors = {
        "Activity timing": [
            "active_duration", "active_fraction"
        ],
        "Signed velocity centroid": ["_centroid_"],
        "Absolute radial speed": ["_speed_"],
        "Temporal motion energy": ["_active_energy_"],
        "Fine velocity bands": ["_band"],
    }

    for title, patterns in descriptors.items():
        indices = np.array([
            i for i, name in enumerate(names3)
            if any(p in name for p in patterns)
        ], dtype=int)

        assert len(indices) > 0, title

        blocks[title] = (
            "general", offset + indices
        )

    for title, pattern in [
        ("Spectrogram spatial pooling", "_pool_"),
        ("Spectrogram DCT", "_dct_"),
        ("Spectrogram gradient orientations", "_hog_"),
    ]:
        indices = np.array([
            i for i, name in enumerate(names8)
            if pattern in name
        ], dtype=int)

        assert len(indices) > 0, title

        blocks[title] = ("shape", indices)

    for space, size in [
        ("general", X.shape[1]),
        ("shape", S.shape[1]),
    ]:
        covered = np.concatenate([
            cols for kind, cols in blocks.values()
            if kind == space
        ])

        assert np.array_equal(
            np.sort(covered), np.arange(size)
        ), f"Feature block coverage error: {space}"

    previous = pd.read_csv(
        OUTPUT / "benchmark_v8/oof_predictions.csv"
    )

    assert previous.sample_id.is_unique

    previous = (
        previous.set_index("sample_id")
        .loc[meta.sample_id]
        .reset_index()
    )

    assert np.array_equal(previous.label.to_numpy(), y)
    assert np.array_equal(
        previous.subject_id.to_numpy(), groups
    )

    folds = previous.fold.to_numpy()
    reference = previous.shape_svm.to_numpy()

    assert set(folds) == set(range(1, 6))

    assert (
        previous.groupby("subject_id").fold.nunique() == 1
    ).all()

    # Select illustrative cases deterministically,
    # without using test recordings.
    correct_falls = np.flatnonzero(
        (y == 6) & (reference == 6)
    )

    pair_errors = np.flatnonzero(
        np.isin(y, PAIR)
        & np.isin(reference, PAIR)
        & (y != reference)
    )

    assert len(correct_falls) > 0
    assert len(pair_errors) > 0

    cases = {
        "correct_fall": int(correct_falls[0]),
        "incorrect_activity": int(pair_errors[0]),
    }

    global_rows = []
    local_rows = []
    case_rows = []

    print("=== ECHOGUARD EXPLAINABILITY ===")
    print("Feature groups:", len(blocks))

    for name, (_, cols) in blocks.items():
        print(f"  {name}: {len(cols)} features")

    for fold in range(1, 6):

        tr = np.flatnonzero(folds != fold)
        va = np.flatnonzero(folds == fold)

        assert not (
            set(groups[tr]) & set(groups[va])
        )

        print(f"\n=== FOLD {fold}/5 ===", flush=True)

        models = fit_models(
            X[tr], S[tr], y[tr], groups[tr]
        )

        base_pred, base_general, base_binary = predict(
            models, X[va], S[va]
        )

        assert np.array_equal(
            base_pred, reference[va]
        ), "V8 predictions failed to reproduce"

        baseline_score = macro_f1(y[va], base_pred)

        print(f"Reference F1: {baseline_score:.6f}")

        # Global grouped permutation importance:
        # jointly shuffle all columns of one block.
        for block_id, (name, (space, cols)) in enumerate(
            blocks.items()
        ):
            rng = np.random.default_rng(
                SEED + fold * 1000 + block_id
            )

            drops = []

            for repeat in range(REPEATS):
                order = rng.permutation(len(va))

                xp = X[va].copy()
                sp = S[va].copy()

                if space == "general":
                    xp[:, cols] = xp[order][:, cols]
                else:
                    sp[:, cols] = sp[order][:, cols]

                pred, _, _ = predict(models, xp, sp)

                drop = baseline_score - macro_f1(
                    y[va], pred
                )

                drops.append(drop)

                global_rows.append({
                    "fold": fold,
                    "feature_group": name,
                    "repeat": repeat + 1,
                    "features": len(cols),
                    "macro_f1_drop": float(drop),
                })

            print(
                f"{name}: "
                f"mean F1 drop={np.mean(drops):+.6f}",
                flush=True,
            )

        # Local feature perturbations using 32
        # training-fold donor recordings.
        for case_name, idx in cases.items():

            if folds[idx] != fold:
                continue

            rng = np.random.default_rng(SEED)

            donors = rng.choice(
                tr, size=32, replace=False
            )

            xp = X[idx:idx + 1]
            sp = S[idx:idx + 1]

            pred, general, binary = predict(
                models, xp, sp
            )

            true_label = int(y[idx])
            pred_label = int(pred[0])

            support = class_support(general, binary)

            case = {
                "case": case_name,
                "sample_id": ids[idx],
                "fold": fold,
                "true_activity": ACTIVITIES[true_label],
                "predicted_activity": ACTIVITIES[pred_label],
                "general_prediction": ACTIVITIES[
                    int(LABELS[np.argmax(general[0])])
                ],
                "specialist_picking_probability": float(
                    binary[0, 0]
                ),
                "specialist_drinking_probability": float(
                    binary[0, 1]
                ),
            }

            for label in LABELS:
                case[f"general_p_{label}"] = float(
                    general[0, label - 1]
                )
                case[f"support_{label}"] = float(
                    support[0, label - 1]
                )

            case_rows.append(case)

            print(
                f"\nLOCAL CASE: {case_name}"
                f"\nTrue: {ACTIVITIES[true_label]}"
                f"\nPredicted: {ACTIVITIES[pred_label]}"
            )

            for name, (space, cols) in blocks.items():

                xx = np.repeat(xp, len(donors), axis=0)
                ss = np.repeat(sp, len(donors), axis=0)

                if space == "general":
                    xx[:, cols] = X[donors][:, cols]
                else:
                    ss[:, cols] = S[donors][:, cols]

                pert_pred, pert_general, pert_binary = predict(
                    models, xx, ss
                )

                pert_support = class_support(
                    pert_general, pert_binary
                )

                predicted_delta = (
                    support[0, pred_label - 1]
                    - pert_support[:, pred_label - 1].mean()
                )

                true_delta = (
                    support[0, true_label - 1]
                    - pert_support[:, true_label - 1].mean()
                )

                local_rows.append({
                    "case": case_name,
                    "feature_group": name,
                    "predicted_support_drop": float(
                        predicted_delta
                    ),
                    "true_support_drop": float(true_delta),
                    "decision_flip_rate": float(
                        np.mean(pert_pred != pred_label)
                    ),
                    "true_label_rate_after_perturbation": float(
                        np.mean(pert_pred == true_label)
                    ),
                })

    global_detail = pd.DataFrame(global_rows)

    global_detail.to_csv(
        DEST / "global_permutation_details.csv",
        index=False,
    )

    fold_importance = (
        global_detail
        .groupby(["feature_group", "fold"], as_index=False)
        .macro_f1_drop.mean()
    )

    global_summary = (
        fold_importance
        .groupby("feature_group")
        .macro_f1_drop
        .agg(
            mean_f1_drop="mean",
            std_across_folds="std",
        )
        .reset_index()
        .sort_values("mean_f1_drop", ascending=False)
    )

    global_summary.to_csv(
        DEST / "global_importance.csv",
        index=False,
    )

    local = pd.DataFrame(local_rows)
    case_frame = pd.DataFrame(case_rows)

    assert len(case_frame) == 2

    local.to_csv(
        DEST / "local_explanations.csv", index=False
    )

    case_frame.to_csv(
        DEST / "local_cases.csv", index=False
    )

    # Global importance visualization.
    plot = global_summary.sort_values("mean_f1_drop")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        plot.feature_group,
        plot.mean_f1_drop * 100,
        xerr=plot.std_across_folds * 100,
        color="#176B87",
        alpha=0.85,
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel("Macro F1 decrease (percentage points)")
    ax.set_title("EchoGuard V8 — Global Feature Importance")

    fig.tight_layout()
    fig.savefig(DEST / "global_importance.png", dpi=200)
    plt.close(fig)

    # Individual prediction explanation charts.
    for case_name in cases:

        subset = local[
            local.case == case_name
        ].sort_values("predicted_support_drop")

        fig, ax = plt.subplots(figsize=(10, 6))

        values = subset.predicted_support_drop

        colors = [
            "#176B87" if value >= 0 else "#D97706"
            for value in values
        ]

        ax.barh(
            subset.feature_group,
            values * 100,
            color=colors,
        )

        ax.axvline(0, color="black", linewidth=0.8)

        ax.set_xlabel("Predicted-class support drop (pp)")
        ax.set_title(
            f"EchoGuard V8 — {case_name.replace('_', ' ')}"
        )

        fig.tight_layout()

        fig.savefig(
            DEST / f"{case_name}.png",
            dpi=200,
        )

        plt.close(fig)

    print("\n=== GLOBAL FEATURE IMPORTANCE ===")
    print(global_summary.to_string(index=False))

    print("\n=== LOCAL EXPLANATION CASES ===")

    print(case_frame[[
        "case",
        "true_activity",
        "predicted_activity",
        "general_prediction",
        "specialist_picking_probability",
        "specialist_drinking_probability",
    ]].to_string(index=False))

    for case_name in cases:
        print(f"\n=== LOCAL: {case_name} ===")

        subset = local[
            local.case == case_name
        ].sort_values(
            "predicted_support_drop",
            ascending=False,
        )

        print(subset.to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Original V8 OOF predictions reproduced: YES")
    print("Subject leakage: 0")
    print("Local explanation cases: 2")
    print("Misclassified cases explained: 1")
    print("Test data accessed: No")
    print("Output directory:", DEST)
    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("PASS: Global and local explanations completed.")


if __name__ == "__main__":
    main()
