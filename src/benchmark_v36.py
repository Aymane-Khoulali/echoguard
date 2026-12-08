"""EchoGuard V36: correlation-pruned multiclass ensembles."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.feature_audit_v33 import load_features
from src.selection_v34 import select_features

from src.benchmark_v4 import (
    catboost,
    extra_trees,
)

from src.benchmark_v13 import multiclass_svm
from src.benchmark_v26 import macro

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v36"

LABELS = np.arange(1, 7)

REPRESENTATIONS = [
    "pruned512",
    "no_duration512",
]


def check(p, n):

    assert p.shape == (n, 6)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def fit_experts(Xtr, ytr, gtr, Xva):

    models = {
        "catboost": catboost(depth=5),
        "trees": extra_trees(),
        "svm": multiclass_svm(
            Xtr, ytr, gtr,
            scale=True,
        ),
    }

    probabilities = {}
    importances = {}

    for name, model in models.items():

        if name != "svm":

            model.fit(Xtr, ytr)

            importances[name] = (
                model.feature_importances_
            )

        assert np.array_equal(
            model.classes_, LABELS
        )

        probabilities[name] = check(
            model.predict_proba(Xva),
            len(Xva),
        )

    return probabilities, importances


def combine(experts):

    return np.mean(
        list(experts.values()),
        axis=0,
    )


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA / "train/metadata.csv",
        dtype={"sample_id": str},
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    X, names, families = load_features(meta)

    assert X.shape == (1331, 9659)

    def load_cache(relative):

        cache = np.load(
            OUTPUT / relative,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"].astype(str),
            ids,
        )

        return cache

    original = load_cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv",
        dtype={"sample_id": str},
    )

    assert alternative.sample_id.is_unique
    assert set(alternative.sample_id) == set(ids)

    alternative = alternative.set_index(
        "sample_id"
    ).loc[ids]

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            alternative[col].to_numpy(),
            meta[col].to_numpy(),
        )

    protocols = {}

    for protocol, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        protocols[protocol] = [
            (
                str(fold),
                np.flatnonzero(folds != fold),
                np.flatnonzero(folds == fold),
            )
            for fold in sorted(np.unique(folds))
        ]

    protocols["unseen_site"] = []

    for site in sorted(np.unique(sites)):

        va = np.flatnonzero(sites == site)

        tr = np.flatnonzero(
            (sites != site)
            & ~np.isin(groups, groups[va])
        )

        protocols["unseen_site"].append(
            (site, tr, va)
        )

    summaries = []
    fold_rows = []
    importance_rows = []

    print("=== ECHOGUARD V36 MULTICLASS ENSEMBLES ===")

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        v34 = load_cache(
            f"benchmark_v34/probabilities_{protocol}.npz"
        )

        v13 = load_cache(
            f"benchmark_v13/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            v34["classes"], LABELS
        )

        assert np.array_equal(
            v13["general_classes"], LABELS
        )

        general_reference = check(
            v13["general_fused"], len(y)
        )

        historical = pd.read_csv(
            OUTPUT / "benchmark_v34"
            / f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        )

        assert historical.sample_id.is_unique
        assert set(historical.sample_id) == set(ids)

        historical = historical.set_index(
            "sample_id"
        ).loc[ids]

        for col in ["label", "subject_id", "site"]:

            assert np.array_equal(
                historical[col].to_numpy(),
                meta[col].to_numpy(),
            )

        reference = historical.v18_reference.to_numpy()

        for representation in REPRESENTATIONS:

            p = check(
                v34[representation], len(y)
            )

            assert np.array_equal(
                LABELS[p.argmax(axis=1)],
                historical[representation].to_numpy(),
            )

        outputs = {}
        coverage = np.zeros(len(y), dtype=int)

        for fold, tr, va in splits:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[tr]) == set(LABELS)

            print(
                f"\nOuter fold/site: {fold}",
                flush=True,
            )

            selectors = select_features(
                X[tr], y[tr],
                sites[tr], names,
            )

            result = {
                "original_direct": general_reference[va]
            }

            for representation in REPRESENTATIONS:

                indices = selectors[representation]

                print(
                    f"Fitting {representation}: "
                    f"{len(indices)} features",
                    flush=True,
                )

                experts, importances = fit_experts(
                    X[tr][:, indices],
                    y[tr],
                    groups[tr],
                    X[va][:, indices],
                )

                experts["lightgbm"] = check(
                    v34[representation][va],
                    len(va),
                )

                for expert, p in experts.items():

                    result[
                        f"{representation}_{expert}"
                    ] = p

                result[
                    f"{representation}_ensemble"
                ] = combine(experts)

                for expert, importance in importances.items():

                    importance = np.asarray(importance)

                    assert len(importance) == len(indices)
                    assert np.isfinite(importance).all()

                    normalized = importance / max(
                        importance.sum(), 1e-12
                    )

                    for index, value in zip(
                        indices, normalized
                    ):

                        importance_rows.append({
                            "protocol": protocol,
                            "fold": fold,
                            "representation": representation,
                            "expert": expert,
                            "feature": names[index],
                            "family": families[index],
                            "normalized_importance": float(value),
                        })

            pruned = result[
                "pruned512_ensemble"
            ]

            no_duration = result[
                "no_duration512_ensemble"
            ]

            result["multiview_ensemble"] = (
                .5*pruned + .5*no_duration
            )

            result["anchored_ensemble"] = (
                .5*general_reference[va]
                + .5*result["multiview_ensemble"]
            )

            observed = np.unique(y[va])

            for name, p in result.items():

                p = check(p, len(va))

                if name not in outputs:

                    outputs[name] = np.full(
                        (len(y), 6), np.nan
                    )

                outputs[name][va] = p

                pred = LABELS[p.argmax(axis=1)]

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                })

                print(
                    f"{name}: {score:.6f}",
                    flush=True,
                )

            fold_rows.append({
                "protocol": protocol,
                "fold": fold,
                "model": "v18_reference",
                "macro_f1": macro(
                    y[va], reference[va], observed
                ),
            })

            coverage[va] += 1

            print(
                "Fold seconds:",
                round(
                    time.perf_counter()-fold_start, 2
                ),
                flush=True,
            )

        assert np.all(coverage == 1)

        frame = meta.copy()

        predictions = {
            name: LABELS[
                check(p, len(y)).argmax(axis=1)
            ]
            for name, p in outputs.items()
        }

        predictions["v18_reference"] = reference

        for name, pred in predictions.items():

            frame[name] = pred

            scores = np.asarray([
                row["macro_f1"]
                for row in fold_rows
                if row["protocol"] == protocol
                and row["model"] == name
            ])

            cm = confusion_matrix(
                y, pred, labels=LABELS
            )

            summaries.append({
                "protocol": protocol,
                "model": name,
                "mean_macro_f1": scores.mean(),
                "fold_std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "errors": int(np.sum(y != pred)),
                "pair_errors": int(
                    cm[3, 4] + cm[4, 3]
                ),
                "picking_recall": cm[3, 3]/cm[3].sum(),
                "drinking_recall": cm[4, 4]/cm[4].sum(),
                "fall_recall": cm[5, 5]/cm[5].sum(),
                "false_falls": int(
                    np.sum((y != 6) & (pred == 6))
                ),
                "corrected_vs_v18": int(
                    np.sum(
                        (reference != y) & (pred == y)
                    )
                ),
                "new_errors_vs_v18": int(
                    np.sum(
                        (reference == y) & (pred != y)
                    )
                ),
            })

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=LABELS,
            **outputs,
        )

        pd.DataFrame(summaries).to_csv(
            DEST / "model_comparison.csv",
            index=False,
        )

        pd.DataFrame(fold_rows).to_csv(
            DEST / "fold_metrics.csv",
            index=False,
        )

        pd.DataFrame(importance_rows).to_csv(
            DEST / "tree_feature_importance.csv",
            index=False,
        )

    summary = pd.DataFrame(summaries)

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original
        + ranking.alternative
    )/2

    ranking["gain_vs_v18_pp"] = 100*(
        ranking.grouped_average
        - ranking.loc[
            "v18_reference",
            "grouped_average",
        ]
    )

    pooled_site = summary[
        summary.protocol == "unseen_site"
    ].set_index("model")

    ranking["unseen_site_pooled"] = (
        pooled_site.pooled_f1
    )

    ranking["site_fold_std"] = (
        pooled_site.fold_std
    )

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V36 MODEL RANKING ===")
    print(ranking.round(6).to_string())

    print("\n=== V36 FULL COMPARISON ===")
    print(summary.round(6).to_string(index=False))

    folds = pd.DataFrame(fold_rows)

    print("\n=== V36 SITE COMPARISON ===")

    site_table = folds[
        folds.protocol == "unseen_site"
    ].pivot(
        index="fold",
        columns="model",
        values="macro_f1",
    )

    print(site_table.round(6).to_string())

    site_table.to_csv(
        DEST / "site_comparison.csv"
    )

    importance = pd.DataFrame(importance_rows)

    family_importance = importance.groupby([
        "protocol",
        "fold",
        "representation",
        "expert",
        "family",
    ]).normalized_importance.sum().reset_index()

    family_importance.to_csv(
        DEST / "family_importance.csv",
        index=False,
    )

    print("\n=== FEATURE FAMILY IMPORTANCE ===")

    grouped = family_importance[
        family_importance.protocol.isin([
            "original", "alternative"
        ])
    ]

    table = grouped.groupby([
        "family",
        "representation",
        "expert",
    ]).normalized_importance.sum().unstack([
        "representation", "expert"
    ]).fillna(0)/10

    print(table.round(4).to_string())

    print("\n=== FINAL VERIFICATION ===")
    print("Outer folds: 17")
    print("Validation protocols: 3")
    print("Outer subject overlap: 0")
    print("Feature selection: fold-local")
    print("SVM calibration: grouped")
    print("Historical LightGBM predictions: verified")
    print("New models: direct six-class classifiers")
    print("Ensemble weights: predefined")
    print("Post-processing of predicted labels: No")
    print("Test data accessed: No")
    print("External data: No")
    print("Deep learning: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V36 multiclass benchmark completed.")


if __name__ == "__main__":
    main()
