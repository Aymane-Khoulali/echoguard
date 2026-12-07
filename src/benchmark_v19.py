"""EchoGuard V19: nested super-class hierarchy."""

import time
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, log_loss, confusion_matrix

from lightgbm import LGBMClassifier

from src.features_v2 import ROOT, DATA
from src.benchmark_v13 import soft_hierarchy

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v19"

LABELS = np.arange(1, 7)
COARSE = np.array([1, 2, 3, 4, 6])
PAIR = np.array([4, 5])

SEED = 42
BLEND = 0.35
EPS = 1e-12

EXPERTS = [
    "lightgbm",
    "extra_trees",
    "svm",
]

CHOICES = EXPERTS + ["ensemble"]


def macro(y, pred, labels):
    return f1_score(
        y, pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


def check(p, n, k):
    assert p.shape == (n, k), p.shape
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)
    return p


def grouped_splits(y, groups):
    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(cv.split(
        np.zeros(len(y)), y, groups
    ))

    for tr, va in splits:
        assert not (
            set(groups[tr]) & set(groups[va])
        )
        assert set(y[tr]) == set(COARSE)

    return splits


def fit_expert(name, X, y, groups):

    assert set(y) == set(COARSE)

    if name == "lightgbm":

        model = LGBMClassifier(
            objective="multiclass",
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=6,
            min_child_samples=15,
            colsample_bytree=0.8,
            subsample=0.85,
            subsample_freq=1,
            reg_alpha=0.1,
            reg_lambda=2.0,
            random_state=SEED,
            n_jobs=4,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )

    elif name == "extra_trees":

        model = ExtraTreesClassifier(
            n_estimators=400,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=SEED,
            n_jobs=4,
        )

    elif name == "svm":

        estimator = make_pipeline(
            StandardScaler(),
            SVC(
                C=3.0,
                kernel="rbf",
                gamma="scale",
            ),
        )

        model = CalibratedClassifierCV(
            estimator=estimator,
            method="sigmoid",
            cv=grouped_splits(y, groups),
            ensemble=False,
        )

    else:
        raise ValueError(name)

    model.fit(X, y)

    assert np.array_equal(
        model.classes_, COARSE
    )

    return model


def nested_coarse(
    matrices, y, groups, train, validation
):
    """Select the coarse classifier using only outer training data."""

    assert not (
        set(groups[train])
        & set(groups[validation])
    )

    inner = {
        name: np.full(
            (len(train), 5), np.nan
        )
        for name in EXPERTS
    }

    coverage = np.zeros(
        len(train), dtype=int
    )

    for it, iv in grouped_splits(
        y[train], groups[train]
    ):

        tr = train[it]
        va = train[iv]

        for name in EXPERTS:

            X = matrices[name]

            model = fit_expert(
                name,
                X[tr],
                y[tr],
                groups[tr],
            )

            inner[name][iv] = check(
                model.predict_proba(X[va]),
                len(va), 5,
            )

        coverage[iv] += 1

    assert np.all(coverage == 1)

    inner["ensemble"] = np.mean(
        [inner[name] for name in EXPERTS],
        axis=0,
    )

    metrics = {}

    for name in CHOICES:

        p = check(
            inner[name], len(train), 5
        )

        pred = COARSE[np.argmax(p, axis=1)]

        metrics[name] = (
            macro(y[train], pred, COARSE),
            -log_loss(
                y[train], p,
                labels=COARSE,
            ),
        )

    selected = max(
        CHOICES,
        key=lambda name: metrics[name],
    )

    required = (
        EXPERTS
        if selected == "ensemble"
        else [selected]
    )

    outer = []

    for name in required:

        X = matrices[name]

        model = fit_expert(
            name,
            X[train],
            y[train],
            groups[train],
        )

        outer.append(
            check(
                model.predict_proba(
                    X[validation]
                ),
                len(validation), 5,
            )
        )

    p = check(
        np.mean(outer, axis=0),
        len(validation), 5,
    )

    return p, selected, metrics


def collapse(p):
    """Convert six probabilities into five family probabilities."""

    return check(
        np.column_stack([
            p[:, 0],
            p[:, 1],
            p[:, 2],
            p[:, 3] + p[:, 4],
            p[:, 5],
        ]),
        len(p), 5,
    )


def conditional(p):
    """Retain relative class 4/5 evidence."""

    pair = p[:, 3:5].copy()
    mass = pair.sum(axis=1)

    valid = mass > EPS

    pair[valid] /= mass[valid, None]
    pair[~valid] = 0.5

    return check(pair, len(p), 2)


def compose(coarse, specialist):

    check(coarse, len(coarse), 5)
    check(specialist, len(coarse), 2)

    p = np.zeros(
        (len(coarse), 6), dtype=float
    )

    p[:, :3] = coarse[:, :3]

    p[:, 3:5] = (
        coarse[:, 3:4] * specialist
    )

    p[:, 5] = coarse[:, 4]

    return check(p, len(p), 6)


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

    # Merge drinking into the picking family.
    yc = y.copy()
    yc[yc == 5] = 4

    assert set(yc) == set(COARSE)

    def load_cache(relative):

        cache = np.load(
            OUTPUT / relative,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], ids
        )

        return cache

    V2 = load_cache(
        "features_v2/train_features.npz"
    )["X"]

    V3 = load_cache(
        "features_v3/train_features.npz"
    )["X"]

    S = load_cache(
        "features_v8/train_features.npz"
    )["X"]

    T = load_cache(
        "features_v10/train_sequences.npz"
    )["X"].reshape(len(y), -1)

    R = load_cache(
        "features_v12/train_features.npz"
    )["X_range"]

    P = load_cache(
        "features_v15/train_features.npz"
    )["X"]

    physics = np.column_stack([V2, V3])

    rich = np.column_stack([
        physics, R, P
    ])

    morphology = np.column_stack([S, T])

    matrices = {
        "lightgbm": physics,
        "extra_trees": rich,
        "svm": morphology,
    }

    for name, X in matrices.items():
        assert X.shape[0] == len(y)
        assert np.isfinite(X).all()
        print(name, "features:", X.shape)

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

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
        "v17_control",
        "v18_control",
        "v19_coarse_direct",
        "v19_coarse_conditional",
        "v19_coarse_blend",
    ]

    fold_rows = []
    summary_rows = []
    selection_rows = []

    print("=== ECHOGUARD V19 SUPER-CLASS HIERARCHY ===")

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        v13 = load_cache(
            f"benchmark_v13/probabilities_{protocol}.npz"
        )

        v17 = load_cache(
            f"benchmark_v17/probabilities_{protocol}.npz"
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

        for cache in [v17, v18]:
            assert np.array_equal(
                cache["classes"], PAIR
            )

        general = check(
            v13["general_fused"], len(y), 6
        )

        s13 = check(
            v13["specialist_all"], len(y), 2
        )

        s17 = check(
            v17["v17_hybrid_25"], len(y), 2
        )

        s18 = check(
            v18["v18_orientation_hybrid"],
            len(y), 2,
        )

        p13 = soft_hierarchy(general, s13)
        p17 = soft_hierarchy(general, s17)
        p18 = soft_hierarchy(general, s18)

        controls = {
            "v13_control": p13,
            "v17_control": p17,
            "v18_control": p18,
        }

        references = [
            (
                "v13_control",
                "benchmark_v13",
                "v13_full_soft",
            ),
            (
                "v17_control",
                "benchmark_v17",
                "v17_hybrid_25",
            ),
            (
                "v18_control",
                "benchmark_v18",
                "v18_orientation_hybrid",
            ),
        ]

        for name, folder, column in references:

            ref = pd.read_csv(
                OUTPUT / folder
                / f"oof_{protocol}.csv"
            )

            assert ref.sample_id.is_unique

            ref = ref.set_index(
                "sample_id"
            ).loc[meta.sample_id]

            for field in [
                "label", "subject_id", "site"
            ]:
                assert np.array_equal(
                    ref[field].to_numpy(),
                    meta[field].to_numpy(),
                )

            assert np.array_equal(
                LABELS[np.argmax(
                    controls[name], axis=1
                )],
                ref[column].to_numpy(),
            )

        base_coarse = collapse(p18)
        base_cond = conditional(p18)

        assert np.allclose(
            compose(base_coarse, base_cond),
            p18,
        )

        outputs = {
            name: np.full(
                (len(y), 6), np.nan
            )
            for name in names
        }

        for name, p in controls.items():
            outputs[name] = p.copy()

        coarse_oof = np.full(
            (len(y), 5), np.nan
        )

        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            print(
                f"\nFold/site: {fold}",
                flush=True,
            )

            coarse, selected, metrics = nested_coarse(
                matrices, yc, groups,
                tr, va,
            )

            coarse_oof[va] = coarse

            selection_rows.append({
                "protocol": protocol,
                "fold": fold,
                "selected": selected,
                "inner_coarse_f1": metrics[selected][0],
                "inner_log_loss": -metrics[selected][1],
            })

            print(
                "Selected:", selected,
                "Inner coarse F1:",
                round(metrics[selected][0], 6),
            )

            # Complete probabilistic hierarchy.
            outputs["v19_coarse_direct"][va] = (
                compose(coarse, s18[va])
            )

            # Replace family probabilities while
            # preserving V18's conditional evidence.
            outputs["v19_coarse_conditional"][va] = (
                compose(coarse, base_cond[va])
            )

            # Conservative blend of coarse probabilities.
            fused_coarse = (
                (1 - BLEND) * base_coarse[va]
                + BLEND * coarse
            )

            outputs["v19_coarse_blend"][va] = (
                compose(
                    fused_coarse,
                    base_cond[va],
                )
            )

            observed = np.unique(y[va])

            for name in names:

                p = check(
                    outputs[name][va], len(va), 6
                )

                pred = LABELS[np.argmax(p, axis=1)]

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

            print(
                f"Fold duration: "
                f"{time.perf_counter()-fold_start:.2f}s",
                flush=True,
            )

        assert np.all(coverage == 1)
        check(coarse_oof, len(y), 5)

        frame = meta.copy()

        old = LABELS[np.argmax(p18, axis=1)]

        for name, p in outputs.items():

            check(p, len(y), 6)

            pred = LABELS[np.argmax(p, axis=1)]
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

            pair_errors = int(
                cm[3, 4] + cm[4, 3]
            )

            summary_rows.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(
                    y, pred, LABELS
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

        old_coarse = COARSE[np.argmax(
            base_coarse, axis=1
        )]

        new_coarse = COARSE[np.argmax(
            coarse_oof, axis=1
        )]

        print("\nCoarse classification diagnostic:")

        print(
            "V18 collapsed Macro F1:",
            round(macro(yc, old_coarse, COARSE), 6)
        )

        print(
            "V19 direct Macro F1:",
            round(macro(yc, new_coarse, COARSE), 6)
        )

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=LABELS,
            coarse_classes=COARSE,
            coarse=coarse_oof,
            **outputs,
        )

    details = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows)
    selections = pd.DataFrame(selection_rows)

    details.to_csv(
        DEST / "fold_metrics.csv", index=False
    )

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    selections.to_csv(
        DEST / "selected_models.csv", index=False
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

    print("\n=== V19 NESTED MODEL SELECTION ===")

    print(
        selections.groupby([
            "protocol", "selected"
        ]).size().to_string()
    )

    print("\n=== V19 MODEL RANKING ===")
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
    print("V13, V17 and V18 controls reproduced: YES")
    print("Validation protocols: 3")
    print("Outer subject leakage: 0")
    print("Inner subject leakage: 0")
    print("Coarse model selection: inner grouped folds")
    print("All final probabilities normalized: YES")
    print("Test data accessed: No")

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: V19 super-class benchmark completed.")


if __name__ == "__main__":
    main()
