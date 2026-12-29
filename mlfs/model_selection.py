"""K-fold cross-validation."""

from __future__ import annotations

from typing import Callable

import numpy as np


def kfold_indices(n: int, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")
    if n_splits > n:
        raise ValueError(f"n_splits must be <= n, got n_splits={n_splits} n={n}")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_splits)
    splits = []
    for i in range(n_splits):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(n_splits) if j != i])
        splits.append((train, test))
    return splits


def cross_val_score(
    model_factory: Callable[[], object],
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    scoring: Callable[[np.ndarray, np.ndarray], float] | None = None,
) -> np.ndarray:
    """Fit and score one model per fold on aligned feature and target samples.

    Only None selects accuracy. A custom scorer is called as scoring(y_true, y_pred).
    """
    from .metrics import accuracy

    n_samples, n_targets = len(X), len(y)
    if n_samples != n_targets:
        raise ValueError(
            f"X and y must have the same number of samples, got {n_samples} and {n_targets}"
        )

    if scoring is None:
        scoring = accuracy
    elif not callable(scoring):
        raise TypeError("scoring must be callable or None")
    scores = []
    for train_idx, test_idx in kfold_indices(n_samples, n_splits=n_splits):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        scores.append(scoring(y[test_idx], pred))
    return np.asarray(scores, dtype=float)
