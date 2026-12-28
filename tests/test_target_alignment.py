import numpy as np
import pytest

from mlfs.gradient_boosting import GradientBoostingBinary
from mlfs.logistic_regression import LogisticRegression
from mlfs.mlp import MLPClassifier
from mlfs.random_forest import RandomForestClassifier
from mlfs.svm import LinearSVM


@pytest.mark.parametrize("classifier", [
    LogisticRegression, GradientBoostingBinary, LinearSVM, MLPClassifier, RandomForestClassifier,
])
def test_target_alignment_checked_before_refit(classifier):
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    expected = classifier().fit(x, y).predict(x)
    model = classifier().fit(x, y[:, None])
    np.testing.assert_array_equal(model.predict(x), expected)
    for bad in (y[:1], y[:3], np.append(y, 1), y.reshape(2, 2)):
        with pytest.raises(ValueError, match="one class label per sample"):
            model.fit(x, bad)
        np.testing.assert_array_equal(model.predict(x), expected)
