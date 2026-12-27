from __future__ import annotations

import numpy as np
import pytest

from mlfs.attention import scaled_dot_product_attention


def test_fully_masked_query_does_not_attend() -> None:
    Q = K = V = np.ones((1, 2, 4))
    mask = np.zeros((1, 2, 2), dtype=bool)
    out, weights = scaled_dot_product_attention(Q, K, V, mask)
    assert np.allclose(weights, 0.0)
    assert np.allclose(out, 0.0)


def test_partial_mask_keeps_normalized_visible_weights() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1, 3, 4))
    mask = np.ones((1, 3, 3), dtype=bool)
    mask[0, 0, 1] = False  # query 0 cannot see key 1
    out, weights = scaled_dot_product_attention(X, X, X, mask)
    assert weights[0, 0, 1] == 0.0
    assert np.allclose(weights[0, 0].sum(), 1.0)
    assert np.allclose(weights.sum(axis=-1), 1.0, atol=1e-5)
    assert out.shape == X.shape


@pytest.mark.parametrize("dtype, magnitude", [(np.int8, 12), (np.float16, 300)])
def test_attention_widens_inputs_before_dot_product(dtype, magnitude):
    query = np.array([[[magnitude], [0]]], dtype=dtype)
    values = np.array([[[1], [0]]], dtype=dtype)
    with np.errstate(over="raise", invalid="raise"):
        out, weights = scaled_dot_product_attention(query, query, values)
    np.testing.assert_allclose(weights[0, 0], [1, 0], atol=1e-12)
    np.testing.assert_allclose(weights[0, 1], [0.5, 0.5])
    np.testing.assert_allclose(out[0, :, 0], [1, 0.5])
