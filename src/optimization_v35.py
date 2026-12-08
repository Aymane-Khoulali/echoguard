"""EchoGuard V35: nested Hyperopt optimization."""

import numpy as np

from functools import partial

from hyperopt import (
    fmin, hp, tpe, Trials, STATUS_OK,
)

from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from src.selection_v34 import select_features
from src.benchmark_v4 import lightgbm
from src.benchmark_v26 import macro

LABELS = np.arange(1, 7)

REPRESENTATIONS = [
    "pruned256",
    "pruned512",
    "no_duration512",
]


def search_space():

    return {
        "representation": hp.choice(
            "representation", REPRESENTATIONS
        ),
        "n_estimators": hp.quniform(
            "n_estimators", 250, 1000, 50
        ),
        "learning_rate": hp.loguniform(
            "learning_rate",
            np.log(.015), np.log(.12),
        ),
        "max_depth": hp.quniform(
            "max_depth", 3, 8, 1
        ),
        "num_leaves": hp.quniform(
            "num_leaves", 7, 63, 2
        ),
        "min_child_samples": hp.quniform(
            "min_child_samples", 5, 50, 5
        ),
        "subsample": hp.uniform(
            "subsample", .65, 1.0
        ),
        "colsample_bytree": hp.uniform(
            "colsample_bytree", .45, 1.0
        ),
        "reg_alpha": hp.loguniform(
            "reg_alpha", np.log(.001), np.log(5)
        ),
        "reg_lambda": hp.loguniform(
            "reg_lambda", np.log(.01), np.log(20)
        ),
        "class_weight": hp.choice(
            "class_weight", [None, "balanced"]
        ),
    }


def normalize_config(config):

    config = dict(config)

    for key in [
        "n_estimators",
        "max_depth",
        "num_leaves",
        "min_child_samples",
    ]:

        config[key] = int(config[key])

    config["num_leaves"] = min(
        config["num_leaves"],
        2**config["max_depth"],
    )

    return config


def build_model(config):

    if config.get("mode") == "fixed":
        return lightgbm()

    params = dict(config)

    params.pop("representation")
    params.pop("mode", None)

    return LGBMClassifier(
        objective="multiclass",
        subsample_freq=1,
        random_state=42,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        **params,
    )


def fit_predict(Xtr, ytr, Xva, config):

    assert set(ytr) == set(LABELS)

    model = build_model(config)

    model.fit(Xtr, ytr)

    assert np.array_equal(
        model.classes_, LABELS
    )

    p = model.predict_proba(Xva)

    assert p.shape == (len(Xva), 6)
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1)

    return p


def prepare_inner(X, y, groups, sites, names, seed):

    cv = GroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=seed,
    )

    cache = []

    for fold, (tr, va) in enumerate(
        cv.split(X, y, groups), 1
    ):

        assert not (
            set(groups[tr]) & set(groups[va])
        )

        assert set(y[tr]) == set(LABELS)

        selectors = select_features(
            X[tr], y[tr], sites[tr], names
        )

        matrices = {}

        for representation in REPRESENTATIONS:

            indices = selectors[representation]

            matrices[representation] = (
                X[tr][:, indices],
                X[va][:, indices],
            )

        cache.append({
            "fold": fold,
            "ytr": y[tr],
            "yva": y[va],
            "matrices": matrices,
        })

    return cache


def evaluate_config(config, cache):

    scores = []

    representation = config["representation"]

    for fold in cache:

        Xtr, Xva = fold["matrices"][representation]

        p = fit_predict(
            Xtr, fold["ytr"], Xva, config
        )

        pred = LABELS[p.argmax(axis=1)]

        score = macro(
            fold["yva"], pred, LABELS
        )

        scores.append(float(score))

    mean = float(np.mean(scores))
    std = float(np.std(scores, ddof=1))

    # Primary criterion: generalization.
    # Small predefined stability penalty.
    utility = mean - .10*std

    return {
        "config": config,
        "mean_f1": mean,
        "std_f1": std,
        "worst_fold": min(scores),
        "fold_scores": scores,
        "utility": utility,
    }


def optimize(
    X, y, groups, sites, names,
    seed=42, max_evals=12,
):

    cache = prepare_inner(
        X, y, groups, sites, names, seed
    )

    records = []

    # Existing untuned configurations remain
    # eligible. Hyperopt must outperform them.

    for representation in REPRESENTATIONS:

        config = {
            "mode": "fixed",
            "representation": representation,
        }

        record = evaluate_config(config, cache)

        records.append(record)

        print(
            f"  FIXED {representation}: "
            f"F1={record['mean_f1']:.6f}, "
            f"std={record['std_f1']:.6f}",
            flush=True,
        )

    def objective(raw):

        config = normalize_config(raw)

        config["mode"] = "tuned"

        record = evaluate_config(config, cache)

        records.append(record)

        print(
            f"  Trial {len(records)-3}/{max_evals}: "
            f"{config['representation']} "
            f"F1={record['mean_f1']:.6f}, "
            f"std={record['std_f1']:.6f}, "
            f"utility={record['utility']:.6f}",
            flush=True,
        )

        return {
            "loss": -record["utility"],
            "status": STATUS_OK,
        }

    fmin(
        fn=objective,
        space=search_space(),
        algo=partial(
            tpe.suggest, n_startup_jobs=5
        ),
        max_evals=max_evals,
        trials=Trials(),
        rstate=np.random.default_rng(seed),
        show_progressbar=False,
    )

    tuned = [
        record for record in records
        if record["config"]["mode"] == "tuned"
    ]

    best_tuned = max(
        tuned, key=lambda r: r["utility"]
    )

    best_selected = max(
        records, key=lambda r: r["utility"]
    )

    return best_tuned, best_selected, records
