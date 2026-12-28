"""A fitted feature must not be broadcast across missing columns."""

import numpy as np
import pytest

from mlfs.naive_bayes import GaussianNB
from mlfs.pca import PCA
from mlfs.preprocessing import MinMaxScaler, StandardScaler


def fit_and_query(model_type, features):
    if model_type is GaussianNB:
        return GaussianNB().fit(features, [0, 0, 1, 1]).predict
    model = PCA(1) if model_type is PCA else model_type()
    return model.fit(features).transform


@pytest.mark.parametrize("model_type", [StandardScaler, MinMaxScaler, PCA, GaussianNB])
@pytest.mark.parametrize("width", [1, 2])
def test_query_requires_the_fitted_feature_count(model_type, width):
    features = np.array([[0, 10], [2, 12], [8, 20], [10, 22]])[:, :width]
    query = fit_and_query(model_type, features)
    before = query(features)
    with pytest.raises(ValueError, match="features"):
        query(np.ones((2, 3 - width)))
    np.testing.assert_array_equal(query(features), before)


@pytest.mark.parametrize("model_type", [StandardScaler, MinMaxScaler, PCA])
def test_transform_preserves_single_row_vectors(model_type):
    query = fit_and_query(model_type, [[0, 10], [2, 12], [8, 20], [10, 22]])
    np.testing.assert_allclose(query([1, 11]), query([[1, 11]])[0])
    with pytest.raises(ValueError, match="features"):
        query([1])


def test_flat_gaussian_queries_are_single_feature_batches():
    query = fit_and_query(GaussianNB, [[0, 10], [2, 12], [8, 20], [10, 22]])
    with pytest.raises(ValueError, match="features"):
        query([1, 9])
    single = fit_and_query(GaussianNB, [0, 2, 8, 10])
    np.testing.assert_array_equal(single([1, 9]), [0, 1])


@pytest.mark.parametrize("model_type", [StandardScaler, MinMaxScaler])
def test_single_feature_scalers_keep_flat_batches(model_type):
    query = fit_and_query(model_type, [[0], [2], [8], [10]])
    np.testing.assert_allclose(query([1, 9]), query([[1], [9]])[:, 0])
