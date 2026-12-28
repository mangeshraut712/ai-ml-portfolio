"""Principal Component Analysis via SVD."""

from __future__ import annotations

import numpy as np

from ._features import check_width


class PCA:
    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X: np.ndarray) -> "PCA":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.size == 0:
            raise ValueError("X must be a non-empty 2-D array")
        max_components = min(X.shape)
        if self.n_components < 1:
            raise ValueError("n_components must be a positive integer")
        if self.n_components > max_components:
            raise ValueError(
                f"n_components ({self.n_components}) cannot exceed min(n_samples, n_features) ({max_components})"
            )
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # economy SVD
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = vt[: self.n_components]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        check_width(X, self.mean_.size)
        Xc = X - self.mean_
        return Xc @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
