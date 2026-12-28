"""Feature alignment before NumPy broadcasting."""

import numpy as np


def check_width(X: np.ndarray, width: int, *, flat_batch: bool = False) -> None:
    """A vector represents a row unless the estimator accepts a batch of scalars."""
    if X.ndim == 1:
        actual = 1 if flat_batch else X.size
    elif X.ndim == 2:
        actual = X.shape[1]
    else:
        raise ValueError("Expected a vector or a matrix of features")
    if actual != width:
        raise ValueError(f"Expected {width} features per sample, got {actual}")
