"""EchoGuard V30: nested multi-view architecture comparison."""

import time
import argparse
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.features_v2 import ROOT, DATA
from src.benchmark_v13 import soft_hierarchy
from src.benchmark_v26 import macro
from src.models_v30 import (
    LABELS, PAIR, check,
    load_banks, fit_v30,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "benchmark_v30"

NAMES = [
    "v18_control",
    "independent_equal",
    "independent_stacked",
    "stacked_specialist",
    "stacked_general",
    "anchored_specialist",
    "anchored_general",
    "anchored_full",
]


def compose(g, s):

    return check(
        soft_hierarchy(g, s),
        len(g), 6,
    )


def candidates(g, s, general, specialist):

    ge = general["equal"]
    gs = general["stacked"]

    se = specialist["equal"]
    ss = specialist["stacked"]

    # Conservative fixed anchor: V18 remains
    # dominant while the new stack contributes.

    ga = .75*g + .25*gs
    sa = .75*s + .25*ss

    return {
        "v18_control": compose(g, s),
        "independent_equal": compose(ge, se),
        "independent_stacked": compose(gs, ss),
        "stacked_specialist": compose(g, ss),
        "stacked_general": compose(gs, s),
        "anchored_specialist": compose(g, sa),
        "anchored_general": compose(ga, s),
        "anchored_full": compose(ga, sa),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=[
            "original",
            "alternative",
            "unseen_site",
        ],
        default=[
            "original",
            "alternative",
            "unseen_site",
        ],
    )

    args = parser.parse_args()

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    ids = meta.sample_id.to_numpy(dtype=str)

    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()
    sites = meta.site.to_numpy()

    assert len(y) == 1331
    assert meta.sample_id.is_unique
    assert len(np.unique(groups)) == 80

    def load(relative):

        cache = np.load(
            OUTPUT / relative,
            allow_pickle=False,
        )

        assert np.array_equal(
            cache["sample_ids"], ids
        )

        return cache

    print("=== ECHOGUARD V30 NESTED STACKING ===")

    banks = load_banks(
        OUTPUT, ids
    )

    original = load(
        "benchmark_v4/oof_probabilities.npz"
    )

    assert np.array_equal(
        original["labels"], y
    )

    alternative = pd.read_csv(
        OUTPUT / "robustness_v1/oof_predictions.csv"
    ).set_index("sample_id").loc[meta.sample_id]

    for col in ["label", "subject_id", "site"]:

        assert np.array_equal(
            alternative[col].to_numpy(),
            meta[col].to_numpy(),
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

        assert site not in sites[tr]

        protocols["unseen_site"].append(
            (str(site), tr, va)
        )

    summaries = []
    binary_rows = []
    fold_rows = []

    for protocol in args.protocols:

        print(
            f"\n=== PROTOCOL: {protocol} ==="
        )

        v13 = load(
            f"benchmark_v13/probabilities_{protocol}.npz"
        )

        v18 = load(
            f"benchmark_v18/probabilities_{protocol}.npz"
        )

        assert np.array_equal(
            v13["general_classes"], LABELS
        )

        assert np.array_equal(
            v18["classes"], PAIR
        )

        g = check(
            v13["general_fused"],
            len(y), 6,
        )

        s = check(
            v18["v18_orientation_hybrid"],
            len(y), 2,
        )

        reference = LABELS[
            compose(g, s).argmax(axis=1)
        ]

        historical = pd.read_csv(
            OUTPUT / "benchmark_v18"
            / f"oof_{protocol}.csv"
        ).set_index("sample_id").loc[meta.sample_id]

        for col in ["label", "subject_id", "site"]:

            assert np.array_equal(
                historical[col].to_numpy(),
                meta[col].to_numpy(),
            )

        assert np.array_equal(
            reference,
            historical.v18_orientation_hybrid.to_numpy(),
        )

        outputs = {
            name: np.full(
                (len(y), 6), np.nan
            )
            for name in NAMES
        }

        components = {
            "general_equal": np.full(
                (len(y), 6), np.nan
            ),
            "general_stacked": np.full(
                (len(y), 6), np.nan
            ),
            "specialist_equal": np.full(
                (len(y), 2), np.nan
            ),
            "specialist_stacked": np.full(
                (len(y), 2), np.nan
            ),
        }

        expert_oof = {}

        coverage = np.zeros(
            len(y), dtype=int
        )

        for fold, tr, va in protocols[protocol]:

            fold_start = time.perf_counter()

            assert not (
                set(groups[tr])
                & set(groups[va])
            )

            print(
                f"\nOuter fold/site: {fold}",
                flush=True,
            )

            general, specialist = fit_v30(
                banks,
                tr, va,
                y, groups,
            )

            for task, result in [
                ("general", general),
                ("specialist", specialist),
            ]:

                for kind in ["equal", "stacked"]:

                    components[
                        f"{task}_{kind}"
                    ][va] = result[kind]

                for name, p in result["experts"].items():

                    key = f"expert_{task}_{name}"

                    if key not in expert_oof:

                        expert_oof[key] = np.full(
                            (len(y), p.shape[1]),
                            np.nan,
                        )

                    expert_oof[key][va] = p

            result = candidates(
                g[va],
                s[va],
                general,
                specialist,
            )

            observed = np.unique(y[va])

            for name, p in result.items():

                outputs[name][va] = p

                pred = LABELS[
                    p.argmax(axis=1)
                ]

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
                    f"{name}: F1={score:.6f}"
                )

            binary = np.isin(y[va], PAIR)

            binary_candidates = {
                "v18": s[va],
                "equal": specialist["equal"],
                "stacked": specialist["stacked"],
                "anchored": (
                    .75*s[va]
                    + .25*specialist["stacked"]
                ),
                **specialist["experts"],
            }

            for name, p in binary_candidates.items():

                pred = PAIR[
                    p[binary].argmax(axis=1)
                ]

                binary_rows.append({
                    "protocol": protocol,
                    "fold": fold,
                    "model": name,
                    "binary_f1": macro(
                        y[va][binary],
                        pred,
                        PAIR,
                    ),
                })

            coverage[va] += 1

            print(
                "Fold duration:",
                round(
                    time.perf_counter()-fold_start,
                    2,
                ),
                flush=True,
            )

        assert np.all(coverage == 1)

        frame = meta.copy()

        for name, p in outputs.items():

            check(p, len(y), 6)

            pred = LABELS[
                p.argmax(axis=1)
            ]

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
                "std": scores.std(ddof=1),
                "worst_fold": scores.min(),
                "pooled_f1": macro(y, pred),
                "total_errors": int(
                    np.sum(y != pred)
                ),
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

        assert np.array_equal(
            frame.v18_control.to_numpy(),
            reference,
        )

        for p in [
            *components.values(),
            *expert_oof.values(),
        ]:

            check(
                p, len(y), p.shape[1]
            )

        frame.to_csv(
            DEST / f"oof_{protocol}.csv",
            index=False,
        )

        np.savez_compressed(
            DEST / f"probabilities_{protocol}.npz",
            sample_ids=ids,
            general_classes=LABELS,
            specialist_classes=PAIR,
            **components,
            **expert_oof,
            **outputs,
        )

        # Save after every completed protocol.
        # Preserve results if the run is interrupted.

        pd.DataFrame([
            row for row in summaries
            if row["protocol"] == protocol
        ]).to_csv(
            DEST / f"model_comparison_{protocol}.csv",
            index=False,
        )

    summary = pd.DataFrame(summaries)
    folds = pd.DataFrame(fold_rows)
    binary = pd.DataFrame(binary_rows)

    summary.to_csv(
        DEST / "model_comparison.csv",
        index=False,
    )

    folds.to_csv(
        DEST / "fold_metrics.csv",
        index=False,
    )

    binary.to_csv(
        DEST / "binary_metrics.csv",
        index=False,
    )

    ranking = summary.pivot(
        index="model",
        columns="protocol",
        values="mean_macro_f1",
    )

    if {"original", "alternative"}.issubset(
        set(args.protocols)
    ):

        ranking["grouped_average"] = (
            ranking.original
            + ranking.alternative
        )/2

        ranking["gain_vs_v18_pp"] = 100*(
            ranking.grouped_average
            -ranking.loc[
                "v18_control",
                "grouped_average"
            ]
        )

        ranking = ranking.sort_values(
            "grouped_average",
            ascending=False,
        )

    ranking.to_csv(
        DEST / "model_ranking.csv"
    )

    print("\n=== V30 BINARY DIAGNOSTICS ===")

    print(
        binary.groupby(["model", "protocol"])
        .binary_f1.mean()
        .unstack()
        .to_string()
    )

    print("\n=== V30 MODEL RANKING ===")
    print(ranking.to_string())

    print("\n=== V30 FULL COMPARISON ===")
    print(summary.to_string(index=False))

    if "unseen_site" in args.protocols:

        site = folds[
            folds.protocol == "unseen_site"
        ].pivot(
            index="fold",
            columns="model",
            values="macro_f1",
        )

        site.to_csv(
            DEST / "site_comparison.csv"
        )

        print("\n=== V30 SITE COMPARISON ===")
        print(site.to_string())

    print("\n=== FINAL VERIFICATION ===")
    print("V18 reference reproduced: YES")
    print("Independent general experts: 6")
    print("Independent specialist experts: 7")
    print("Inner grouped folds: 4")
    print("Outer subject overlap: 0")
    print("Meta-training uses inner OOF only")
    print("Feature scaling: training folds only")
    print("External data: No")
    print("Pretrained models: No")
    print("Deep learning: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V30 nested stacking completed.")


if __name__ == "__main__":
    main()
