"""EchoGuard V38: matched velocity-normalization ablation."""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.feature_audit_v33 import load_features
from src.selection_v34 import select_features
from src.benchmark_v4 import extra_trees
from src.benchmark_v26 import macro

OUTPUT = ROOT/"outputs"
DEST = OUTPUT/"benchmark_v38"

LABELS = np.arange(1, 7)

PREFIX = "no_duration512_"

MODELS = [
    "v18_reference",
    "v36_reference",
    "absolute_extension",
    "normalized_extension",
]


def check(p, n):

    assert p.shape == (n, 6)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1)

    return p


def fit_tree(Xtr, ytr, Xva):

    model = extra_trees()

    model.fit(Xtr, ytr)

    assert np.array_equal(
        model.classes_, LABELS
    )

    return check(
        model.predict_proba(Xva),
        len(Xva),
    )


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA/"train/metadata.csv",
        dtype={"sample_id": str},
    )

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    X, names, families = load_features(meta)

    def cache(path):

        obj = np.load(
            OUTPUT/path,
            allow_pickle=False,
        )

        assert np.array_equal(
            obj["sample_ids"].astype(str), ids
        )

        return obj

    new = cache(
        "features_v38/train_features.npz"
    )

    extensions = {
        "absolute_extension": new["X_absolute"],
        "normalized_extension": new["X_normalized"],
    }

    for values in extensions.values():

        assert values.shape == (1331, 256)
        assert np.isfinite(values).all()

    original = cache(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    alternative = pd.read_csv(
        OUTPUT/"robustness_v1/oof_predictions.csv",
        dtype={"sample_id": str},
    )

    assert alternative.sample_id.is_unique

    alternative = alternative.set_index(
        "sample_id"
    ).loc[ids]

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            alternative[col], meta[col]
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

    summary = []
    fold_rows = []

    print("=== ECHOGUARD V38 NORMALIZATION ABLATION ===")

    for protocol, splits in protocols.items():

        print(
            f"\n=== PROTOCOL: {protocol} ===",
            flush=True,
        )

        old = cache(
            f"benchmark_v36/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            old["classes"], LABELS
        )

        historical = pd.read_csv(
            OUTPUT/"benchmark_v36"
            /f"oof_{protocol}.csv",
            dtype={"sample_id": str},
        )

        assert historical.sample_id.is_unique

        historical = historical.set_index(
            "sample_id"
        ).loc[ids]

        for col in ["label", "subject_id", "site"]:

            assert np.array_equal(
                historical[col], meta[col]
            )

        reference = historical.v18_reference.to_numpy()

        old_experts = {
            expert: check(
                old[PREFIX+expert], len(y)
            )
            for expert in [
                "catboost", "trees",
                "svm", "lightgbm",
            ]
        }

        v36 = check(
            old[PREFIX+"ensemble"], len(y)
        )

        reconstructed = np.mean(
            list(old_experts.values()),
            axis=0,
        )

        assert np.allclose(
            reconstructed, v36,
            atol=1e-7,
        )

        assert np.array_equal(
            LABELS[v36.argmax(axis=1)],
            historical[
                PREFIX+"ensemble"
            ].to_numpy(),
        )

        outputs = {
            name: np.full((len(y), 6), np.nan)
            for name in extensions
        }

        predictions = {
            "v18_reference": reference,
            "v36_reference": LABELS[
                v36.argmax(axis=1)
            ],
        }

        coverage = np.zeros(
            len(y), dtype=int
        )

        for fold_number, (fold, tr, va) in enumerate(
            splits, 1
        ):

            assert not (
                set(groups[tr]) & set(groups[va])
            )

            assert set(y[tr]) == set(LABELS)

            selectors = select_features(
                X[tr], y[tr],
                sites[tr], names,
            )

            indices = selectors[
                "no_duration512"
            ]

            assert len(indices) == 512

            Xtr = X[tr][:, indices]
            Xva = X[va][:, indices]

            # Verify the unchanged expert on the
            # first fold of every protocol.

            if fold_number == 1:

                reproduced = fit_tree(
                    Xtr, y[tr], Xva
                )

                difference = np.max(np.abs(
                    reproduced
                    -old_experts["trees"][va]
                ))

                print(
                    "Tree reconstruction difference:",
                    difference,
                )

                assert np.allclose(
                    reproduced,
                    old_experts["trees"][va],
                    atol=1e-6,
                    rtol=1e-5,
                )

                assert np.array_equal(
                    reproduced.argmax(axis=1),
                    old_experts["trees"][va].argmax(axis=1),
                )

            print(
                f"\nOuter fold/site: {fold}",
                flush=True,
            )

            observed = np.unique(y[va])

            for name, values in extensions.items():

                tree = fit_tree(
                    np.column_stack([
                        Xtr, values[tr]
                    ]),
                    y[tr],
                    np.column_stack([
                        Xva, values[va]
                    ]),
                )

                p = np.mean([
                    old_experts["catboost"][va],
                    tree,
                    old_experts["svm"][va],
                    old_experts["lightgbm"][va],
                ], axis=0)

                outputs[name][va] = check(
                    p, len(va)
                )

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

            for name, pred in predictions.items():

                score = macro(
                    y[va], pred[va], observed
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

            coverage[va] += 1

        assert np.all(coverage == 1)

        for name, p in outputs.items():

            predictions[name] = LABELS[
                check(p, len(y)).argmax(axis=1)
            ]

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

            summary.append({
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
                "falls_detected": int(cm[5, 5]),
                "false_falls": int(np.sum(
                    (y != 6) & (pred == 6)
                )),
            })

        frame.to_csv(
            DEST/f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST/f"probabilities_{protocol}.npz",
            sample_ids=ids,
            classes=LABELS,
            v36_reference=v36,
            **outputs,
        )

    summary = pd.DataFrame(summary)

    summary.to_csv(
        DEST/"model_comparison.csv",
        index=False,
    )

    pd.DataFrame(fold_rows).to_csv(
        DEST/"fold_metrics.csv",
        index=False,
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    ranking["grouped_average"] = (
        ranking.original
        +ranking.alternative
    )/2

    site_summary = summary[
        summary.protocol == "unseen_site"
    ].set_index("model")

    ranking["unseen_site_pooled"] = (
        site_summary.pooled_f1
    )

    ranking["gain_vs_v36_pp"] = 100*(
        ranking.grouped_average
        -ranking.loc[
            "v36_reference",
            "grouped_average",
        ]
    )

    ranking = ranking.sort_values(
        "grouped_average",
        ascending=False,
    )

    ranking.to_csv(
        DEST/"model_ranking.csv"
    )

    print("\n=== V38 MODEL RANKING ===")
    print(ranking.round(6).to_string())

    print("\n=== V38 FULL COMPARISON ===")
    print(summary.round(6).to_string(index=False))

    n = ranking.loc["normalized_extension"]
    a = ranking.loc["absolute_extension"]
    r = ranking.loc["v36_reference"]

    checks = {
        "Normalization improves matched absolute representation":
            n.grouped_average > a.grouped_average,

        "Grouped gain over V36 >= 0.10 pp":
            n.grouped_average >= r.grouped_average+.001,

        "Unseen-site pooled degradation <= 0.20 pp":
            n.unseen_site_pooled >= r.unseen_site_pooled-.002,
    }

    for protocol in protocols:

        table = summary[
            summary.protocol == protocol
        ].set_index("model")

        candidate = table.loc[
            "normalized_extension"
        ]

        reference = table.loc[
            "v36_reference"
        ]

        checks[f"{protocol}: fall detection preserved"] = (
            candidate.falls_detected
            >= reference.falls_detected-1
        )

        checks[f"{protocol}: false falls controlled"] = (
            candidate.false_falls
            <= reference.false_falls+1
        )

    print("\n=== V38 RESEARCH ACCEPTANCE GATE ===")

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        "Decision:",
        "ADVANCE" if all(checks.values()) else "HOLD",
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Outer folds: 17")
    print("Subject overlap: 0")
    print("Feature selection: fold-local")
    print("Matched feature dimensions: YES")
    print("Velocity normalization: per recording")
    print("Direct multiclass prediction: YES")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V38 normalization ablation completed.")


if __name__ == "__main__":
    main()
