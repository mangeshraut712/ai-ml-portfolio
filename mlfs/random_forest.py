"""Random forest via bootstrap aggregation of decision trees."""

from __future__ import annotations

import numpy as np

from ._targets import aligned_targets
from .decision_tree import DecisionTreeClassifier


class RandomForestClassifier:
    """Sample one feature subset per tree.

    max_features accepts "sqrt", None for all columns, or an integer
    between one and the number of input columns, inclusive.
    """

    def __init__(
        self,
        n_estimators: int = 10,
        max_depth: int = 5,
        max_features: str | int | None = "sqrt",
        seed: int = 0,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.trees_: list[DecisionTreeClassifier] = []
        self.feat_idx_: list[np.ndarray] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        y = aligned_targets(y, len(X))
        n, d = X.shape
        if d == 0:
            raise ValueError("X must have at least one feature")
        budget = self.max_features
        if isinstance(budget, str) and budget == "sqrt":
            k = max(1, int(np.sqrt(d)))
        elif budget is None:
            k = d
        elif (
            isinstance(budget, (int, np.integer))
            and not isinstance(budget, (bool, np.timedelta64))
            and 1 <= budget <= d
        ):
            k = int(budget)
        else:
            raise ValueError(f'max_features must be "sqrt", None, or an integer from 1 to {d}')

        self.trees_, self.feat_idx_ = [], []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            feats = rng.choice(d, size=k, replace=False)
            tree = DecisionTreeClassifier(max_depth=self.max_depth)
            tree.fit(X[idx][:, feats], y[idx])
            self.trees_.append(tree)
            self.feat_idx_.append(feats)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        votes = []
        for tree, feats in zip(self.trees_, self.feat_idx_):
            votes.append(tree.predict(X[:, feats]))
        votes_arr = np.vstack(votes)
        # majority vote per column
        out = []
        for col in votes_arr.T:
            vals, counts = np.unique(col, return_counts=True)
            out.append(vals[np.argmax(counts)])
        return np.asarray(out)
