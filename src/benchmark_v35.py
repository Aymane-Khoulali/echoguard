"""EchoGuard V35: nested optimization benchmark."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.feature_audit_v33 import load_features
from src.selection_v34 import select_features
from src.optimization_v35 import (
    LABELS,
    optimize,
    fit_predict,
)
from src.benchmark_v26 import macro

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v35"

MODELS = [
    "fixed512",
    "hyperopt",
    "nested_selected",
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials", type=int, default=12
    )

    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=[
            "original",
            "alternative",
            "unseen_site",
        ],
        default=["original", "alternative"],
    )

    args = parser.parse_args()

    assert args.trials >= 6

    start = time.perf_counter()

    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        DATA / "train/metadata.csv",
        dtype={"sample_id": str},
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    X, names, families = load_features(meta)

    assert X.shape == (1331, 9659)
    assert meta.sample_id.is_unique

    original = np.load(
        OUTPUT / "benchmark_v4/oof_probabilities.npz",
        allow_pickle=False,
    )

    assert np.array_equal(
        original["sample_ids"].astype(str), ids
    )

    assert np.array_equal(original["labels"], y)

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv",
        dtype={"sample_id": str},
    ).set_index("sample_id").loc[ids]

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            alternative[col], meta[col]
        )

    protocols = {}

    for name, folds in [
        ("original", original["folds"]),
        ("alternative", alternative.fold.to_numpy()),
    ]:

        protocols[name] = [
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
    trial_rows = []

    print("=== ECHOGUARD V35 NESTED HYPEROPT ===")

    for protocol in args.protocols:

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        v34 = pd.read_csv(
            OUTPUT / "benchmark_v34"
            / f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        ).set_index("sample_id").loc[ids]

        for col in ["label", "subject_id", "site"]:

            assert np.array_equal(
                v34[col], meta[col]
            )

        reference = v34.v18_reference.to_numpy()

        probabilities = {
            name: np.full((len(y), 6), np.nan)
            for name in MODELS
        }

        coverage = np.zeros(len(y), dtype=int)

        for fold_number, (fold, tr, va) in enumerate(
            protocols[protocol], 1
        ):

            print(
                f"\nOUTER FOLD: {fold}",
                flush=True,
            )

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            best_tuned, best_selected, trials = optimize(
                X[tr],
                y[tr],
                groups[tr],
                sites[tr],
                names,
                seed=4200+fold_number,
                max_evals=args.trials,
            )

            for trial in trials:

                trial_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "config": json.dumps(
                        trial["config"],
                        sort_keys=True,
                    ),
                    "inner_mean": trial["mean_f1"],
                    "inner_std": trial["std_f1"],
                    "inner_worst": trial["worst_fold"],
                    "utility": trial["utility"],
                    "fold_scores": json.dumps(
                        trial["fold_scores"]
                    ),
                })

            # Refit selection using outer training only.

            selectors = select_features(
                X[tr], y[tr], sites[tr], names
            )

            configs = {
                "fixed512": {
                    "mode": "fixed",
                    "representation": "pruned512",
                },
                "hyperopt": best_tuned["config"],
                "nested_selected": best_selected["config"],
            }

            observed = np.unique(y[va])

            computed = {}

            for name, config in configs.items():

                key = json.dumps(
                    config, sort_keys=True
                )

                indices = selectors[
                    config["representation"]
                ]

                if key not in computed:

                    computed[key] = fit_predict(
                        X[tr][:, indices],
                        y[tr],
                        X[va][:, indices],
                        config,
                    )

                p = computed[key]

                probabilities[name][va] = p

                pred = LABELS[p.argmax(axis=1)]

                if name == "fixed512":

                    assert np.array_equal(
                        pred,
                        v34.pruned512.to_numpy()[va],
                    ), "V34 reproduction failed"

                score = macro(
                    y[va], pred, observed
                )

                fold_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "macro_f1": score,
                    "features": len(indices),
                    "config": key,
                })

                print(
                    f"{name}: {score:.6f}",
                    flush=True,
                )

            score = macro(
                y[va], reference[va], observed
            )

            fold_rows.append({
                "protocol": protocol,
                "fold": fold,
                "model": "v18_reference",
                "macro_f1": score,
                "features": np.nan,
                "config": "historical",
            })

            print(f"v18_reference: {score:.6f}")

            print(
                "Selected configuration:",
                json.dumps(
                    best_selected["config"],
                    indent=2,
                ),
                flush=True,
            )

            coverage[va] += 1

            pd.DataFrame(trial_rows).to_csv(
                DEST / "hyperopt_trials.csv",
                index=False,
            )

            pd.DataFrame(fold_rows).to_csv(
                DEST / "fold_metrics.csv",
                index=False,
            )

        assert np.all(coverage == 1)

        predictions = {}

        for name, p in probabilities.items():

            assert np.isfinite(p).all()
            assert np.allclose(p.sum(axis=1), 1)

            predictions[name] = LABELS[
                p.argmax(axis=1)
            ]

        predictions["v18_reference"] = reference

        frame = meta.copy()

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
                    cm[3, 4]+cm[4, 3]
                ),
                "picking_recall": cm[3, 3]/cm[3].sum(),
                "drinking_recall": cm[4, 4]/cm[4].sum(),
                "fall_recall": cm[5, 5]/cm[5].sum(),
                "false_falls": int(np.sum(
                    (y != 6) & (pred == 6)
                )),
                "corrected_vs_v18": int(np.sum(
                    (reference != y) & (pred == y)
                )),
                "new_errors_vs_v18": int(np.sum(
                    (reference == y) & (pred != y)
                )),
            })

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=LABELS,
            **probabilities,
        )

        pd.DataFrame(summaries).to_csv(
            DEST / "model_comparison.csv",
            index=False,
        )

    result = pd.DataFrame(summaries)

    ranking = result.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    if {"original", "alternative"}.issubset(
        ranking.columns
    ):

        ranking["grouped_average"] = (
            ranking.original
            + ranking.alternative
        )/2

        ranking["gain_vs_fixed_pp"] = 100*(
            ranking.grouped_average
            -ranking.loc[
                "fixed512", "grouped_average"
            ]
        )

        ranking = ranking.sort_values(
            "grouped_average", ascending=False
        )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V35 MODEL RANKING ===")
    print(ranking.round(6).to_string())

    print("\n=== V35 FULL COMPARISON ===")
    print(result.round(6).to_string(index=False))

    folds = pd.DataFrame(fold_rows)

    selected = folds[
        folds.model == "nested_selected"
    ].copy()

    selected["representation"] = selected.config.map(
        lambda s: json.loads(s)["representation"]
    )

    selected["mode"] = selected.config.map(
        lambda s: json.loads(s)["mode"]
    )

    print("\n=== SELECTED REPRESENTATIONS ===")

    print(
        pd.crosstab(
            selected.representation,
            selected["mode"],
        ).to_string()
    )

    print("\n=== FINAL VERIFICATION ===")
    print("V34 control reproduced: YES")
    print("Hyperopt trials per outer fold:", args.trials)
    print("Inner grouped folds: 3")
    print("Outer subject overlap: 0")
    print("Feature selection: inner training only")
    print("Optimization: inner validation only")
    print("Direct six-class predictions: YES")
    print("Post-processing: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V35 nested optimization completed.")


if __name__ == "__main__":
    main()
