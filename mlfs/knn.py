"""k-Nearest Neighbors classifier."""

from __future__ import annotations

import numpy as np

from ._targets import aligned_targets


class KNNClassifier:
    def __init__(self, k: int = 5):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        """Store a snapshot of the training rows and their class labels."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-dimensional array")
        if not X.size:
            raise ValueError("Training requires at least one sample and one feature")
        y = aligned_targets(y, len(X))
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite feature values")
        self.X_, self.y_ = X.copy(), y.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "X_"):
            raise ValueError("Call fit before predict")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-dimensional array")
        if X.shape[1] != self.X_.shape[1]:
            raise ValueError("X must have the same number of features as training data")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite feature values")
        k = min(self.k, len(self.X_))
        preds = []
        for x in X:
            # Scale intermediate products to avoid squaring extreme differences.
            dist = np.hypot.reduce(self.X_ - x, axis=1, initial=0.0)
            nn = np.argsort(dist, kind="stable")[:k]
            vals, counts = np.unique(self.y_[nn], return_counts=True)
            preds.append(vals[np.argmax(counts)])
        return np.asarray(preds)
