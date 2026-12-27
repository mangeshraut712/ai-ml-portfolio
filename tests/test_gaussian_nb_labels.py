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


def test_representable_variance_survives_overflow_in_sum_of_squares():
    X = [[-1, 2], [1, 2], [-1e154, 2], [1e154, 2]]
    with np.errstate(over="raise"):
        model = GaussianNB().fit(X, ["narrow", "narrow", "wide", "wide"])
        np.testing.assert_allclose(model.var_["wide"], [1e308, 1e-9])
        assert model.predict([[1e4, 2]]).tolist() == ["wide"]


def test_unrepresentable_variance_does_not_replace_a_fitted_classifier():
    model = GaussianNB().fit([[0], [1]], ["first", "second"])
    with pytest.raises(FloatingPointError, match="variance"):
        model.fit([[-1e200], [1e200]], ["other", "other"])
    assert model.predict([[0]]).tolist() == ["first"]


@pytest.mark.parametrize("constant", [1e160, 1e308])
def test_constant_column_has_no_effect_with_unequal_class_sizes(constant):
    X = [[constant, k % 2] for k in range(7)] + [[constant, 10], [constant, 11]]
    model = GaussianNB().fit(X, ["a"] * 7 + ["b"] * 2)
    for label in model.classes_:
        assert model.mean_[label][0] == constant
        assert model.var_[label][0] == 1e-9
    assert model.predict([[constant, 0], [constant, 11]]).tolist() == ["a", "b"]


@pytest.mark.parametrize("scale", [1.0, 1e154])
def test_flat_single_feature_matches_column_input(scale: float) -> None:
    values = np.array([-1.0, 1.0, -3.0, 3.0]) * scale / 3
    labels = np.array(["narrow", "narrow", "wide", "wide"])
    column = GaussianNB().fit(values[:, None], labels)
    flat = GaussianNB().fit(values, labels)
    np.testing.assert_array_equal(flat.predict(values), column.predict(values[:, None]))
    for label in flat.classes_:
        assert np.isscalar(flat.mean_[label]) and np.isscalar(flat.var_[label])
        np.testing.assert_allclose(flat.mean_[label], column.mean_[label][0])
        np.testing.assert_allclose(flat.var_[label], column.var_[label][0])


@pytest.mark.parametrize("spread", [0.0, 1e-8, 1.0])
def test_shared_likelihood_cannot_erase_discriminating_feature(spread):
    labels = ["a", "a", "b", "b"]
    shared = [-spread, spread] * 2
    signal = [0, 1, 10, 11]
    model = GaussianNB().fit(np.column_stack((shared, signal)), labels)
    query = [[1e10, 0], [1e10, 11]]
    assert model.predict(query).tolist() == ["a", "b"]


def test_identical_single_feature_likelihood_preserves_majority_prior():
    model = GaussianNB().fit([0, 0, 0], ["a", "b", "b"])
    assert model.predict([1e5]).tolist() == ["b"]
