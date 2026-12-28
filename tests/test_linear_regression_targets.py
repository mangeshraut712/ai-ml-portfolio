import numpy as np
import pytest

from mlfs.linear_regression import LinearRegression


@pytest.mark.parametrize("targets", [[3.0], [3.0, 4.0]])
def test_linear_regression_rejects_misaligned_targets(targets):
    features = np.array([[0.0], [1.0], [2.0]])
    with pytest.raises(ValueError, match="same number of samples"):
        LinearRegression().fit(features, targets)


def test_linear_regression_rejects_empty_training_data():
    with pytest.raises(ValueError, match="at least one sample"):
        LinearRegression().fit(np.empty((0, 1)), [])


def test_linear_regression_keeps_column_target_support():
    features = np.array([[0.0], [1.0], [2.0]])
    targets = np.array([[1.0], [3.0], [5.0]])
    model = LinearRegression(lr=0.1).fit(features, targets)
    np.testing.assert_allclose(model.predict(features), targets[:, 0], atol=1e-5)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["features", "targets"])
def test_invalid_refit_preserves_previous_predictions(field, bad):
    features = np.array([[0.0], [1.0], [2.0]])
    targets = np.array([1.0, 3.0, 5.0])
    model = LinearRegression(lr=0.1).fit(features, targets)
    before = model.predict(features)
    x, y = features.copy(), targets.copy()
    if field == "features":
        x[1, 0] = bad
    else:
        y[1] = bad
    with pytest.raises(ValueError, match="finite"):
        model.fit(x, y)
    np.testing.assert_array_equal(model.predict(features), before)


def test_overflow_during_refit_does_not_publish_partial_weights():
    features = np.array([[1.0], [2.0], [3.0]])
    model = LinearRegression(n_iter=4).fit(features, [2, 4, 6])
    before = model.predict(features)
    with pytest.raises(FloatingPointError, match="diverged"):
        model.fit(features * 1e160, [2, 4, 6])
    np.testing.assert_array_equal(model.predict(features), before)
