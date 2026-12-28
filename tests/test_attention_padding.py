from fractions import Fraction

import numpy as np
import pytest

from mlfs.attention import scaled_dot_product_attention


@pytest.mark.parametrize("padding", [np.nan, np.inf, -np.inf])
def test_excluded_padding_cannot_contaminate_visible_or_empty_queries(padding):
    q = k = np.ones((1, 2, 1))
    v = np.array([[[7.0, 3.0], [padding, 2.0]]])
    mask = np.array([[True, False], [False, False]])

    with np.errstate(invalid="raise"):
        output, weights = scaled_dot_product_attention(q, k, v, mask)

    np.testing.assert_array_equal(weights, [[[1, 0], [0, 0]]])
    np.testing.assert_array_equal(output, [[[7, 3], [0, 0]]])


@pytest.mark.parametrize("mask", [None, [[[True, False], [False, True]]]])
def test_visible_missing_value_is_rejected_even_if_weight_underflows(mask):
    q = np.ones((1, 2, 1))
    k = np.array([[[1000.0], [-1000.0]]])
    v = np.array([[[7.0], [np.nan]]])
    with pytest.raises(ValueError, match="visible"):
        scaled_dot_product_attention(q, k, v, mask)


def test_visibility_is_per_batch():
    q = k = np.ones((2, 2, 1))
    v = np.array([[[7.0], [np.nan]], [[np.inf], [9.0]]])
    mask = np.array([[[True, False]], [[False, True]]])
    output, _ = scaled_dot_product_attention(q, k, v, mask)
    np.testing.assert_array_equal(output, [[[7], [7]], [[9], [9]]])


@pytest.mark.parametrize("dtype", [float, object])
def test_vector_values_validate_each_key_across_queries(dtype):
    q = k = np.ones((1, 2, 1))
    v = np.array([4.0, np.nan], dtype=dtype)
    mask = np.array([[True, False], [False, False]])
    output, _ = scaled_dot_product_attention(q, k, v, mask)
    np.testing.assert_array_equal(output, [[4, 0]])
    assert np.isnan(v[1])
    mask[1, 1] = True
    with pytest.raises(ValueError, match="visible"):
        scaled_dot_product_attention(q, k, v, mask)


def test_object_values_retain_numeric_product_and_masked_padding():
    q = k = np.ones((1, 2, 1))
    v = np.array([[[1 + 2j], [Fraction(1, 3)]]], dtype=object)
    output, weights = scaled_dot_product_attention(q, k, v)
    np.testing.assert_array_equal(output, weights @ v)
    v[0, 1, 0] = np.inf
    output, _ = scaled_dot_product_attention(q, k, v, [[True, False]])
    np.testing.assert_array_equal(output, [[[1 + 2j], [1 + 2j]]])
