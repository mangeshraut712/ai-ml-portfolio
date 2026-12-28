"""Binary logistic regression with L1/L2 regularization."""

from __future__ import annotations

import numpy as np

from ._targets import encode_binary_targets


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def _probabilities(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    scores = X @ weights
    # Some BLAS backends return infinity without raising. Check before clipping.
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite logistic regression score")
    return sigmoid(scores)


class LogisticRegression:
    def __init__(
        self,
        lr: float = 0.1,
        n_iter: int = 2000,
        l1: float = 0.0,
        l2: float = 0.0,
        fit_intercept: bool = True,
    ):
        self.lr = lr
        self.n_iter = n_iter
        self.l1 = l1
        self.l2 = l2
        self.fit_intercept = fit_intercept

    def _design_matrix(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("Expected a two-dimensional feature matrix")
        if not np.isfinite(X).all():
            raise ValueError("Expected finite feature values")
        if not self.fit_intercept:
            return X
        return np.c_[np.ones(len(X)), X]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """Fit two finite numeric classes from a vector or single-column target.

        Predictions retain the original labels. The larger label is positive.
        """
        Xb = self._design_matrix(X)
        n = len(Xb)
        classes, y = encode_binary_targets(y, n)
        weights = np.zeros(Xb.shape[1])
        with np.errstate(over="raise", invalid="raise"):
            for _ in range(self.n_iter):
                p = _probabilities(Xb, weights)
                grad = (Xb.T @ (p - y)) / n
                reg = self.l2 * weights + self.l1 * np.sign(weights)
                if self.fit_intercept:
                    reg[0] = 0.0
                weights -= self.lr * (grad + reg)
        if not np.isfinite(weights).all():
            raise FloatingPointError("Logistic regression diverged during training")
        self.classes_, self.w_ = classes, weights
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of the higher class label, classes_[1]."""
        Xb = self._design_matrix(X)
        with np.errstate(over="raise", invalid="raise"):
            return _probabilities(Xb, self.w_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[(self.predict_proba(X) >= 0.5).astype(int)]
