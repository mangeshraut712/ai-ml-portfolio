"""Convergence checks for the gradient descent teaching variants."""

from itertools import pairwise

import numpy as np
import pytest

from mlfs.gradient_descent import batch_gd, minibatch_gd, sgd

A = np.diag([1.0, 4.0])
TARGET = np.array([2.0, -1.0])


def bowl_grad(x):
    # f(x) = 0.5 (x - t)^T A (x - t); minimum at TARGET
    return A @ (x - TARGET)


def least_squares(n=64, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    w_true = np.array([1.5, -0.5])
    y = X @ w_true
    return X, y, w_true


def test_batch_gd_reaches_the_minimum_and_records_shrinking_gradients():
    x, hist = batch_gd(bowl_grad, np.zeros(2), lr=0.2, steps=200)
    np.testing.assert_allclose(x, TARGET, atol=1e-6)
    assert len(hist) == 200
    assert hist[0] == pytest.approx(np.linalg.norm(bowl_grad(np.zeros(2))))
    assert hist[-1] < 1e-6
    assert all(later <= earlier + 1e-12 for earlier, later in pairwise(hist))


@pytest.mark.parametrize(
    "gradient", [lambda x: x, lambda x: x[:], lambda x: x.copy()], ids=["alias", "view", "copy"]
)
def test_batch_gd_records_norm_before_updating_a_shared_gradient(gradient):
    start = np.array([3.0, 4.0])
    result, history = batch_gd(gradient, start, lr=0.5, steps=3)
    assert history == pytest.approx([5.0, 2.5, 1.25])
    np.testing.assert_allclose(result, [0.375, 0.5])
    np.testing.assert_array_equal(start, [3.0, 4.0])


def test_batch_gd_diverges_when_the_step_is_too_large():
    # Stable only for lr < 2 / largest eigenvalue = 0.5
    _, hist = batch_gd(bowl_grad, np.zeros(2), lr=0.6, steps=50)
    assert hist[-1] > hist[0]


def test_integer_start_points_are_not_modified_or_truncated():
    x0 = np.array([0, 0])
    x, _ = batch_gd(bowl_grad, x0, lr=0.2, steps=200)
    assert x.dtype == float
    np.testing.assert_allclose(x, TARGET, atol=1e-6)
    assert x0.tolist() == [0, 0]


def test_sgd_fits_noise_free_least_squares():
    X, y, w_true = least_squares()

    def grad_i(w, i):
        return (X[i] @ w - y[i]) * X[i]

    w = sgd(grad_i, np.zeros(2), n=len(X), lr=0.05, steps=3000)
    np.testing.assert_allclose(w, w_true, atol=1e-3)


def test_sgd_is_reproducible_for_a_seed():
    X, y, _ = least_squares()

    def grad_i(w, i):
        return (X[i] @ w - y[i]) * X[i]

    a = sgd(grad_i, np.zeros(2), n=len(X), steps=50, seed=3)
    b = sgd(grad_i, np.zeros(2), n=len(X), steps=50, seed=3)
    np.testing.assert_array_equal(a, b)


def test_minibatch_gd_fits_and_draws_distinct_indices():
    X, y, w_true = least_squares()
    batches = []

    def grad_batch(w, idx):
        batches.append(idx)
        Xb, yb = X[idx], y[idx]
        return Xb.T @ (Xb @ w - yb) / len(idx)

    w = minibatch_gd(grad_batch, np.zeros(2), n=len(X), batch_size=8, lr=0.2, steps=500)
    np.testing.assert_allclose(w, w_true, atol=1e-4)
    assert all(len(idx) == 8 and len(set(idx.tolist())) == 8 for idx in batches)


def test_minibatch_larger_than_the_dataset_uses_every_row_once():
    seen = []

    def grad_batch(w, idx):
        seen.append(sorted(idx.tolist()))
        return np.zeros_like(w)

    minibatch_gd(grad_batch, np.zeros(1), n=5, batch_size=16, steps=3)
    assert seen == [[0, 1, 2, 3, 4]] * 3
