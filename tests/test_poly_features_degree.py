from __future__ import annotations

import numpy as np
import pytest

from mlfs.bias_variance import poly_features


def test_poly_features_rejects_non_positive_degree() -> None:
    X = np.array([[1.0], [2.0]])
    with pytest.raises(ValueError, match="positive integer"):
        poly_features(X, 0)
    with pytest.raises(ValueError, match="positive integer"):
        poly_features(X, -1)
    assert poly_features(X, 2).shape == (2, 2)


def test_vector_powers_keep_one_row_per_training_target() -> None:
    from mlfs.linear_regression import LinearRegression

    x = np.array([1, 2, 3], dtype=np.uint8)
    features = poly_features(x, 2)
    np.testing.assert_array_equal(features, [[1, 1], [2, 4], [3, 9]])
    model = LinearRegression(n_iter=2).fit(features, x)
    assert model.predict(features).shape == x.shape


def test_powers_keep_feature_blocks_for_matrix_input() -> None:
    x = np.array([[2, 3], [4, 5]])
    np.testing.assert_array_equal(poly_features(x, 2), [[2, 3, 4, 9], [4, 5, 16, 25]])


@pytest.mark.parametrize("degree", [np.int8(127), np.uint8(255)])
def test_fixed_width_degree_does_not_wrap(degree) -> None:
    with np.errstate(over="raise"):
        features = poly_features(np.array([[1.0], [-1.0]]), degree)
    assert features.shape == (2, int(degree))
    np.testing.assert_array_equal(features[:, -1], [1, -1])


@pytest.mark.parametrize("degree", [True, np.bool_(True), 1.5, np.timedelta64(1, "D")])
def test_degree_requires_an_integer_count(degree) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        poly_features(np.ones((2, 1)), degree)


@pytest.mark.parametrize("x", [np.array(2), np.ones((2, 3, 1))])
def test_ambiguous_sample_dimensions_are_rejected(x) -> None:
    with pytest.raises(ValueError, match="vector or a sample-by-feature matrix"):
        poly_features(x, 2)
