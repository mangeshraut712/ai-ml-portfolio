import numpy as np
import pytest

from mlfs.gradient_boosting import GradientBoostingBinary
from mlfs.logistic_regression import LogisticRegression


X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
Y = np.array([0, 0, 1, 1])


@pytest.mark.parametrize("classifier", [LogisticRegression, GradientBoostingBinary])
@pytest.mark.parametrize("ids", [[1, 2], [-1, 1], [2**60, 2**60 + 1], [False, True],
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
    [0, 0, 0, 0], [0, 1, 2, 2], [0, 1, 0, np.nan], [0, 0, np.inf, np.inf],
])
def test_invalid_binary_targets_do_not_replace_a_fitted_model(classifier, bad):
    model = classifier().fit(X, Y)
    with pytest.raises(ValueError):
        model.fit(X, bad)
    np.testing.assert_array_equal(model.predict(X), Y)
