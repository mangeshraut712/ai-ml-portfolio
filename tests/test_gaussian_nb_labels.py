from __future__ import annotations

import numpy as np
import pytest

from mlfs.naive_bayes import GaussianNB


def test_gaussian_nb_keeps_string_labels() -> None:
    X = np.array([[0.0], [1.0], [0.1], [1.1]])
    y = np.array(["cat", "dog", "cat", "dog"])
    pred = GaussianNB().fit(X, y).predict(X)
    assert list(pred) == ["cat", "dog", "cat", "dog"]


def test_gaussian_nb_far_query_never_returns_none() -> None:
    # Constant features give a tiny variance, so a far query scores below -1e18.
    X = np.array([[0.0], [0.0], [10.0], [10.0]])
    y = np.array([0, 0, 1, 1])
    pred = GaussianNB().fit(X, y).predict(np.array([[1e6]]))
    assert pred[0] == 1


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_features_are_rejected_before_scoring_or_refitting(value):
    model = GaussianNB().fit([[0], [1], [10], [11]], ["a", "a", "b", "b"])
    with pytest.raises(ValueError, match="finite"):
        model.predict([[value]])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[value]], ["other"])
    assert model.predict([[12]]).tolist() == ["b"]


def test_extreme_query_reports_when_all_class_scores_overflow():
    model = GaussianNB().fit([[0], [1], [10], [11]], ["a", "a", "b", "b"])
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="class"):
        model.predict([[1e155]])


def test_large_variance_can_still_give_a_finite_score():
    model = GaussianNB().fit([[0], [1], [-1e150], [1e150]], [0, 0, 1, 1])
    with np.errstate(over="raise"):
        assert model.predict([[1e155]]).tolist() == [1]
