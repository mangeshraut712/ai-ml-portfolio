import numpy as np
import pytest

from mlfs.random_forest import RandomForestClassifier


@pytest.mark.parametrize(
    "budget",
    [0, -1, 5, 0.5, 1.9, "2", True, np.bool_(True), np.timedelta64(1, "ns"), np.timedelta64(1, "D")],
)
def test_invalid_feature_budget_does_not_replace_a_fitted_forest(budget):
    X = np.arange(80).reshape(20, 4)
    y = (X[:, 0] >= 40).astype(int)
    model = RandomForestClassifier(max_features=1).fit(X, y)
    trees = model.trees_
    original = model.predict(X)
    model.max_features = budget
    with pytest.raises(ValueError, match="max_features"):
        model.fit(X, y)
    assert model.trees_ is trees
    np.testing.assert_array_equal(model.predict(X), original)


@pytest.mark.parametrize("budget, count", [("sqrt", 2), (None, 4), (1, 1), (np.int64(3), 3)])
def test_feature_budget_samples_distinct_columns(budget, count):
    X = np.arange(80).reshape(20, 4)
    y = (X[:, 0] >= 40).astype(int)
    model = RandomForestClassifier(max_features=budget).fit(X, y)
    assert len(model.feat_idx_) == model.n_estimators
    for columns in model.feat_idx_:
        assert len(columns) == len(set(columns)) == count
    np.testing.assert_array_equal(model.predict(X), y)


def test_all_features_requires_a_nonempty_feature_axis():
    with pytest.raises(ValueError, match="feature"):
        RandomForestClassifier(max_features=None).fit(np.empty((2, 0)), np.array([0, 1]))
