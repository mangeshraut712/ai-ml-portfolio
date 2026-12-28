"""Bias–variance demonstration via polynomial regression degree sweep."""

from __future__ import annotations

import numpy as np

from .linear_regression import LinearRegression


def make_toy_regression(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.linspace(-1, 1, n)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.15, size=n)
    return X, y


def poly_features(X: np.ndarray, degree: int) -> np.ndarray:
    """Stack powers by degree, treating a vector as one feature per sample."""
    if (
        isinstance(degree, (bool, np.timedelta64))
        or not isinstance(degree, (int, np.integer))
        or degree < 1
    ):
        raise ValueError(f"degree must be a positive integer, got {degree}")
    # Widen before taking powers so integer and half-precision columns do not overflow.
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    elif X.ndim != 2:
        raise ValueError("X must be a vector or a sample-by-feature matrix")
    X = X.astype(np.result_type(X.dtype, np.float64), copy=False)
    cols = [X**d for d in range(1, int(degree) + 1)]
    return np.hstack(cols)


def bias_variance_curve(
    degrees: list[int] | None = None, seed: int = 0
) -> list[dict]:
    """Train/test MSE vs polynomial degree (classic U-shape intuition)."""
    if degrees is None:
        degrees = [1, 2, 3, 5, 8, 12]
    X, y = make_toy_regression(seed=seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    split = int(0.7 * len(X))
    tr, te = idx[:split], idx[split:]
    rows = []
    for d in degrees:
        Phi_tr = poly_features(X[tr], d)
        Phi_te = poly_features(X[te], d)
        model = LinearRegression(lr=0.05, n_iter=4000, l2=1e-4)
        model.fit(Phi_tr, y[tr])
        train_mse = float(np.mean((model.predict(Phi_tr) - y[tr]) ** 2))
        test_mse = float(np.mean((model.predict(Phi_te) - y[te]) ** 2))
        rows.append({"degree": d, "train_mse": train_mse, "test_mse": test_mse})
    return rows
