import numpy as np
import pytest

from mlfs.gradient_boosting import GradientBoostingBinary
from mlfs.logistic_regression import LogisticRegression


X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
Y = np.array([0, 0, 1, 1])


@pytest.mark.parametrize("classifier", [LogisticRegression, GradientBoostingBinary])
@pytest.mark.parametrize("ids", [[1, 2], [-1, 1], [2**60, 2**60 + 1], [False, True],
    np.array([1.5, 2.5], dtype=object),
    [2**1024, 2**1024 + 1],
    np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64),
])
def test_binary_ids_do_not_change_training(classifier, ids):
    labels = np.array(ids)[Y]
    baseline = classifier().fit(X, Y)
    model = classifier().fit(X, labels[:, None])
    np.testing.assert_allclose(model.predict_proba(X), baseline.predict_proba(X))
    np.testing.assert_array_equal(model.predict(X), labels)
    np.testing.assert_array_equal(model.classes_, ids)
    assert model.predict(X).dtype == labels.dtype


@pytest.mark.parametrize("classifier", [LogisticRegression, GradientBoostingBinary])
@pytest.mark.parametrize("bad", [
    np.array([0, 0, np.inf, np.inf], dtype=object),
    np.array([0, 0, "1", "1"], dtype=object),
    np.array([0, 0, np.timedelta64(1, "ns"), np.timedelta64(1, "ns")], dtype=object),
    [0, 0, 0, 0], [0, 1, 2, 2], [0, 1, 0, np.nan], [0, 0, np.inf, np.inf],
])
def test_invalid_binary_targets_do_not_replace_a_fitted_model(classifier, bad):
    model = classifier().fit(X, Y)
    with pytest.raises(ValueError):
        model.fit(X, bad)
    np.testing.assert_array_equal(model.predict(X), Y)


@pytest.mark.parametrize("classifier", [
    LogisticRegression(), LogisticRegression(fit_intercept=False), GradientBoostingBinary(),
])
@pytest.mark.parametrize("invalid", [X.ravel(), np.asarray(1.0)])
def test_failed_refit_preserves_class_mapping(classifier, invalid):
    model = classifier.fit(X, Y)
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit(invalid, Y + 10)
    np.testing.assert_array_equal(model.predict(X), Y)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("intercept", [True, False])
def test_logistic_invalid_measurement_never_becomes_a_class(bad, intercept):
    model = LogisticRegression(fit_intercept=intercept, n_iter=50).fit(X, Y)
    before = model.predict_proba(X)
    invalid = X.copy()
    invalid[1] = bad
    for predict in (model.predict, model.predict_proba):
        with pytest.raises(ValueError, match="finite"):
            predict(invalid)
    with pytest.raises(ValueError, match="finite"):
        model.fit(invalid, Y + 10)
    np.testing.assert_array_equal(model.predict_proba(X), before)
    np.testing.assert_array_equal(model.predict(X), Y)


def test_logistic_overflow_keeps_previous_labels_and_probabilities():
    model = LogisticRegression(n_iter=50).fit(X, Y)
    before = model.predict_proba(X)
    with pytest.raises(FloatingPointError):
        model.fit(X * 1e200, Y + 10)
    np.testing.assert_array_equal(model.predict_proba(X), before)
    np.testing.assert_array_equal(model.predict(X), Y)


def test_logistic_prediction_rejects_overflow_but_accepts_large_finite_scores():
    model = LogisticRegression(n_iter=1, lr=4).fit(X, Y)
    assert model.predict([[1e100]]).item() == 1
    with pytest.raises(FloatingPointError):
        model.predict([[np.finfo(float).max]])
