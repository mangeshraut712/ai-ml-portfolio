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
