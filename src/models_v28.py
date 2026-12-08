"""EchoGuard V28: complementary classical specialists."""

import numpy as np

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectPercentile,
    f_classif,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.calibration import CalibratedClassifierCV

SEED = 42


def fit_specialist(X, y, groups, kind):

    assert set(y) == {4, 5}

    cv = GroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(
        cv.split(X, y, groups)
    )

    for tr, va in splits:

        assert not (
            set(groups[tr]) & set(groups[va])
        )

        assert set(y[tr]) == {4, 5}
        assert set(y[va]) == {4, 5}

    if kind == "selected":

        estimator = make_pipeline(
            VarianceThreshold(),
            SelectPercentile(
                score_func=f_classif,
                percentile=35,
            ),
            StandardScaler(),
            SVC(
                C=3.0,
                kernel="rbf",
                gamma="scale",
            ),
        )

    elif kind == "trees":

        estimator = ExtraTreesClassifier(
            n_estimators=400,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=4,
        )

    else:

        raise ValueError(kind)

    model = CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=splits,
        ensemble=False,
    )

    model.fit(X, y)

    assert np.array_equal(
        model.classes_, [4, 5]
    )

    return model
