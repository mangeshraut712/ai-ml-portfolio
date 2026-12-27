"""K-Means clustering (Lloyd)."""

from __future__ import annotations

import numpy as np


class KMeans:
    def __init__(self, n_clusters: int = 3, n_iter: int = 100, seed: int = 0):
        self.n_clusters = n_clusters
        self.n_iter = n_iter
        self.seed = seed

    def fit(self, X: np.ndarray) -> "KMeans":
        """Seed from distinct observations, retaining all rows in centroid updates.

        Raises ValueError before replacing a fitted model if fewer than
        n_clusters distinct feature vectors are available.
        """
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("X must be a 2-D array with at least one feature")
        if self.n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer")
        if self.n_clusters > len(X):
            raise ValueError(
                f"n_clusters ({self.n_clusters}) cannot exceed the number of samples ({len(X)})"
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite feature values")
        # Distinct row indices can still hold identical feature vectors.
        # Preserve input order for seeded runs and keep all samples in Lloyd updates.
        _, first = np.unique(X, axis=0, return_index=True)
        if self.n_clusters > len(first):
            raise ValueError("n_clusters cannot exceed the number of distinct observations")
        idx = rng.choice(np.sort(first), size=self.n_clusters, replace=False)
        self.centroids_ = X[idx].copy()
        for _ in range(self.n_iter):
            labels = self.predict(X)
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members):
                    self.centroids_[k] = members.mean(axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "centroids_"):
            raise ValueError("Call fit before predict")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.centroids_.shape[1]:
            raise ValueError(
                "X must be a 2-D array with the same number of features as the training data"
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite feature values")
        # Scale intermediate products to avoid squaring extreme differences.
        dist = np.hypot.reduce(X[:, None, :] - self.centroids_[None, :, :], axis=2)
        return np.argmin(dist, axis=1)
