"""EchoGuard: subject-purged leave-one-site-out validation."""

import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score, confusion_matrix

from src.features_v2 import ROOT, DATA
from src.explainability_v2 import fit_models, predict

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "site_robustness_v1"

LABELS = np.arange(1, 7)
PAIR = np.array([4, 5])

ACTIVITIES = [
    "Walking",
    "Sitting down",
    "Standing up",
    "Picking up an object",
    "Drinking",
    "Falling forward",
]


def evaluate(y, pred):
    observed = np.unique(y)

    cm = confusion_matrix(
        y, pred, labels=LABELS
    )

    per_class = f1_score(
        y, pred,
        labels=LABELS,
        average=None,
        zero_division=0,
    )

    pair_mask = np.isin(y, PAIR)

    return {
        "macro_f1": float(
            f1_score(
                y, pred,
                labels=observed,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1_all_six": float(
            f1_score(
                y, pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy": float(np.mean(y == pred)),
        "classes_present": len(observed),
        "picking_f1": (
            float(per_class[3])
            if 4 in observed else np.nan
        ),
        "drinking_f1": (
            float(per_class[4])
            if 5 in observed else np.nan
        ),
        "falling_f1": (
            float(per_class[5])
            if 6 in observed else np.nan
        ),
        "fall_recall": (
            float(cm[5, 5] / cm[5].sum())
            if cm[5].sum() else np.nan
        ),
        "fall_support": int(cm[5].sum()),
        "missed_falls": int(
            cm[5].sum() - cm[5, 5]
        ),
        "pair_errors": int(
            cm[3, 4] + cm[4, 3]
        ),
        "pair_support": int(pair_mask.sum()),
        "pair_accuracy": (
            float(np.mean(y[pair_mask] == pred[pair_mask]))
            if pair_mask.any() else np.nan
        ),
        "total_errors": int(np.sum(y != pred)),
    }


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    subjects = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(meta) == 1331
    assert len(set(subjects)) == 80
    assert len(set(sites)) == 7

    assert meta.sample_id.is_unique
    assert not meta[
        ["sample_id", "label", "subject_id", "site"]
    ].isna().any().any()

    paths = [
        "validation_v1/baseline_train_features.npz",
        "features_v2/train_features.npz",
        "features_v3/train_features.npz",
        "features_v8/train_features.npz",
    ]

    caches = [
        np.load(OUTPUT / path, allow_pickle=False)
        for path in paths
    ]

    for cache in caches:
        assert np.array_equal(ids, cache["sample_ids"])
        assert np.isfinite(cache["X"]).all()

    assert np.array_equal(y, caches[0]["y"])

    X0, X2, X3, S = [
        cache["X"] for cache in caches
    ]

    X = np.column_stack([X0, X2, X3])

    assert X.shape == (1331, 766)
    assert S.shape == (1331, 992)

    v4_oof = np.full(len(y), -1, dtype=int)
    v8_oof = np.full(len(y), -1, dtype=int)

    coverage = np.zeros(len(y), dtype=int)

    results = []
    class_rows = []

    print("=== ECHOGUARD LEAVE-ONE-SITE-OUT ===")
    print("Training recordings:", len(y))
    print("Subjects:", len(set(subjects)))
    print("Recording sites:", len(set(sites)))
    print("Subject purging: ENABLED")

    for site in sorted(set(sites)):
        site_start = time.perf_counter()

        va = np.flatnonzero(sites == site)

        held_subjects = np.unique(subjects[va])

        candidate_train = sites != site

        # Prevent both site leakage and subject leakage.
        train_mask = (
            candidate_train
            & ~np.isin(subjects, held_subjects)
        )

        tr = np.flatnonzero(train_mask)

        purged = int(
            candidate_train.sum() - train_mask.sum()
        )

        assert site not in set(sites[tr])

        assert not (
            set(subjects[tr]) & set(subjects[va])
        )

        assert set(y[tr]) == set(LABELS)

        print(f"\n=== HELD-OUT SITE: {site} ===")
        print("Training recordings:", len(tr))
        print("Validation recordings:", len(va))
        print("Training subjects:", len(set(subjects[tr])))
        print("Validation subjects:", len(held_subjects))
        print("Purged cross-site recordings:", purged)
        print("Validation classes:", sorted(set(y[va])))

        models = fit_models(
            X[tr],
            S[tr],
            y[tr],
            subjects[tr],
        )

        v8_pred, general, _ = predict(
            models, X[va], S[va]
        )

        v4_pred = LABELS[
            np.argmax(general, axis=1)
        ]

        v4_oof[va] = v4_pred
        v8_oof[va] = v8_pred

        coverage[va] += 1

        for name, pred in [
            ("v4", v4_pred),
            ("v8", v8_pred),
        ]:
            metrics = evaluate(y[va], pred)

            row = {
                "site": site,
                "model": name,
                "train_samples": len(tr),
                "validation_samples": len(va),
                "train_subjects": len(set(subjects[tr])),
                "validation_subjects": len(held_subjects),
                "purged_samples": purged,
                **metrics,
            }

            results.append(row)

            cm = confusion_matrix(
                y[va], pred, labels=LABELS
            )

            pd.DataFrame(
                cm,
                index=ACTIVITIES,
                columns=ACTIVITIES,
            ).to_csv(
                DEST / f"confusion_{site}_{name}.csv"
            )

            for i, label in enumerate(LABELS):
                support = int(cm[i].sum())

                class_rows.append({
                    "site": site,
                    "model": name,
                    "label": int(label),
                    "activity": ACTIVITIES[i],
                    "support": support,
                    "correct": int(cm[i, i]),
                    "recall": (
                        float(cm[i, i] / support)
                        if support else np.nan
                    ),
                })

            print(
                f"{name}: "
                f"Macro F1={metrics['macro_f1']:.6f} | "
                f"Pair errors={metrics['pair_errors']} | "
                f"Missed falls={metrics['missed_falls']}",
                flush=True,
            )

        print(
            f"Site duration: "
            f"{time.perf_counter()-site_start:.2f}s",
            flush=True,
        )

    assert np.all(coverage == 1)

    assert set(v4_oof).issubset(set(LABELS))
    assert set(v8_oof).issubset(set(LABELS))

    frame = meta.copy()
    frame["v4"] = v4_oof
    frame["v8"] = v8_oof

    frame.to_csv(
        DEST / "oof_predictions.csv", index=False
    )

    metrics = pd.DataFrame(results)

    metrics.to_csv(
        DEST / "site_metrics.csv", index=False
    )

    pd.DataFrame(class_rows).to_csv(
        DEST / "site_class_metrics.csv", index=False
    )

    summary = []

    for name, pred in [
        ("v4", v4_oof),
        ("v8", v8_oof),
    ]:
        subset = metrics[metrics.model == name]

        summary.append({
            "model": name,
            "mean_site_macro_f1": float(
                subset.macro_f1.mean()
            ),
            "std_across_sites": float(
                subset.macro_f1.std(ddof=1)
            ),
            "worst_site": subset.loc[
                subset.macro_f1.idxmin(), "site"
            ],
            "worst_site_f1": float(
                subset.macro_f1.min()
            ),
            **evaluate(y, pred),
        })

        cm = confusion_matrix(y, pred, labels=LABELS)

        pd.DataFrame(
            cm,
            index=ACTIVITIES,
            columns=ACTIVITIES,
        ).to_csv(
            DEST / f"pooled_confusion_{name}.csv"
        )

    summary = pd.DataFrame(summary)

    summary.to_csv(
        DEST / "model_comparison.csv", index=False
    )

    comparison = metrics.pivot(
        index="site",
        columns="model",
        values="macro_f1",
    )

    comparison["v8_gain"] = (
        comparison["v8"] - comparison["v4"]
    )

    comparison.to_csv(
        DEST / "site_comparison.csv"
    )

    ax = (
        comparison[["v4", "v8"]] * 100
    ).plot.bar(
        figsize=(11, 6),
        color=["#94A3B8", "#176B87"],
    )

    ax.set_ylabel("Macro F1 (%)")
    ax.set_xlabel("Unseen recording site")
    ax.set_ylim(0, 100)

    ax.set_title(
        "EchoGuard — Leave-One-Site-Out Generalization"
    )

    ax.legend(["V4 general ensemble", "V8 specialist"])

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        DEST / "site_comparison.png", dpi=200
    )

    plt.close()

    manifest = {
        "method": "subject-purged leave-one-site-out",
        "sites": len(set(sites)),
        "subjects": len(set(subjects)),
        "recordings": len(y),
        "site_overlap": 0,
        "subject_overlap": 0,
        "oof_coverage": 1.0,
        "test_data_accessed": False,
        "elapsed_seconds": time.perf_counter() - start,
    }

    (DEST / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\n=== SITE COMPARISON ===")
    print(comparison.to_string())

    print("\n=== DETAILED SITE METRICS ===")

    print(metrics[[
        "site",
        "model",
        "validation_samples",
        "purged_samples",
        "classes_present",
        "macro_f1",
        "picking_f1",
        "drinking_f1",
        "fall_recall",
        "missed_falls",
        "pair_errors",
    ]].to_string(index=False))

    print("\n=== GLOBAL SITE ROBUSTNESS SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== FINAL VERIFICATION ===")
    print("Site leakage: 0")
    print("Subject leakage: 0")
    print("OOF coverage: 100%")
    print("Test data accessed: No")

    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )

    print("PASS: Leave-one-site-out evaluation completed.")


if __name__ == "__main__":
    main()
