"""Linear regression with optional L2 regularization (Ridge)."""

from __future__ import annotations

import numpy as np


class LinearRegression:
    def __init__(
        self,
        lr: float = 0.01,
        n_iter: int = 1000,
        l2: float = 0.0,
        fit_intercept: bool = True,
    ):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.fit_intercept = fit_intercept

    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        if not self.fit_intercept:
            return X
        return np.c_[np.ones(len(X)), X]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        Xb = self._add_intercept(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).reshape(-1)
        n = len(Xb)
        if n == 0:
            raise ValueError("Training requires at least one sample")
        if y.size != n:
            raise ValueError("X and y must have the same number of samples")
        if not np.isfinite(Xb).all() or not np.isfinite(y).all():
            raise ValueError("Training features and targets must be finite")

        # Publish only a completed fit so a failed retry leaves the model usable.
        weights = np.zeros(Xb.shape[1])
        try:
            with np.errstate(over="raise", invalid="raise"):
                for _ in range(self.n_iter):
                    pred = Xb @ weights
                    err = pred - y
                    grad = (Xb.T @ err) / n
                    # Do not regularize intercept
                    reg = self.l2 * weights
                    if self.fit_intercept:
                        reg[0] = 0.0
                    weights -= self.lr * (grad + reg)
        except FloatingPointError as error:
            raise FloatingPointError("Linear regression diverged during training") from error
        if not np.isfinite(weights).all():
            raise FloatingPointError("Linear regression diverged during training")
        self.w_ = weights
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xb = self._add_intercept(np.asarray(X, dtype=float))
        return Xb @ self.w_
