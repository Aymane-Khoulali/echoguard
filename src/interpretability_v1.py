"""EchoGuard: interpretable reference model comparison."""

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
)
from sklearn.metrics import f1_score

from src.features_v2 import ROOT, DATA

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "interpretability_v1"

LABELS = np.arange(1, 7)
SEED = 42


def interpretable_tree():
    return DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=10,
        random_state=SEED,
    )


def interpretable_logistic():
    return make_pipeline(
        VarianceThreshold(),
        SelectKBest(f_classif, k=24),
        StandardScaler(),
        LogisticRegression(
            C=1,
            max_iter=3000,
            random_state=SEED,
        ),
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    ids = meta.sample_id.to_numpy(dtype=str)
    y = meta.label.to_numpy()
    groups = meta.subject_id.to_numpy()

    cache = np.load(
        OUTPUT / "features_v3/train_features.npz",
        allow_pickle=False,
    )

    assert np.array_equal(ids, cache["sample_ids"])

    X = cache["X"]

    assert X.shape == (1331, 280)
    assert np.isfinite(X).all()

    partitions = {
        "original": (
            "benchmark_v8/oof_predictions.csv",
            "shape_svm",
        ),
        "alternative": (
            "robustness_v1/oof_predictions.csv",
            "v8",
        ),
    }

    factories = {
        "decision_tree_depth4": interpretable_tree,
        "logistic_24_features": interpretable_logistic,
    }

    results = []

    print("=== ECHOGUARD INTERPRETABILITY BENCHMARK ===")

    for partition, (path, reference_column) in partitions.items():

        previous = pd.read_csv(OUTPUT / path)

        assert previous.sample_id.is_unique
        assert set(previous.sample_id) == set(meta.sample_id)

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

        assert set(folds) == set(range(1, 6))
        assert (
            previous.groupby("subject_id").fold.nunique() == 1
        ).all()

        predictions = {
            "v8_reference":
                previous[reference_column].to_numpy()
        }

        print(f"\n=== PARTITION: {partition} ===")

        for name, factory in factories.items():

            oof = np.full(len(y), -1, dtype=int)
            coverage = np.zeros(len(y), dtype=int)

            for fold in range(1, 6):

                tr = np.flatnonzero(folds != fold)
                va = np.flatnonzero(folds == fold)

                assert not (
                    set(groups[tr]) & set(groups[va])
                )

                model = factory()
                model.fit(X[tr], y[tr])

                oof[va] = model.predict(X[va])
                coverage[va] += 1

            assert np.all(coverage == 1)

            predictions[name] = oof

        frame = meta.copy()
        frame["fold"] = folds

        for name, pred in predictions.items():

            assert set(pred).issubset(set(LABELS))

            scores = [
                f1_score(
                    y[folds == fold],
                    pred[folds == fold],
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                )
                for fold in range(1, 6)
            ]

            per_class = f1_score(
                y, pred,
                labels=LABELS,
                average=None,
                zero_division=0,
            )

            row = {
                "partition": partition,
                "model": name,
                "mean_macro_f1": float(np.mean(scores)),
                "std_macro_f1": float(np.std(scores, ddof=1)),
                "pooled_f1": float(
                    f1_score(
                        y, pred,
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "picking_f1": float(per_class[3]),
                "drinking_f1": float(per_class[4]),
                "falling_f1": float(per_class[5]),
            }

            results.append(row)
            frame[name] = pred

            print(
                f"{name}: "
                f"F1={row['mean_macro_f1']:.6f}"
            )

        frame.to_csv(
            DEST / f"oof_{partition}.csv",
            index=False,
        )

    ranking = pd.DataFrame(results)

    ranking.to_csv(
        DEST / "model_comparison.csv",
        index=False,
    )

    print("\n=== INTERPRETABILITY MODEL COMPARISON ===")
    print(ranking.to_string(index=False))

    print("\n=== AVERAGE ACROSS PARTITIONS ===")

    print(
        ranking.groupby("model")["mean_macro_f1"]
        .mean()
        .sort_values(ascending=False)
        .to_string()
    )

    print("\nSubject leakage: 0")
    print("Test data accessed: No")
    print("PASS: Interpretable model comparison completed.")


if __name__ == "__main__":
    main()
