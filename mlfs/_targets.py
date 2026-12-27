"""Target alignment and binary logistic loss encoding."""

import numpy as np


def aligned_targets(y: np.ndarray, n: int) -> np.ndarray:
    labels = np.asarray(y)
    if labels.shape not in ((n,), (n, 1)):
        raise ValueError("Expected one class label per sample")
    return labels.reshape(-1)


def encode_binary_targets(y: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    labels = aligned_targets(y, n)
    if labels.dtype.kind not in "biuf" or not np.isfinite(labels).all():
        raise ValueError("Expected finite numeric class labels")
    # Encode before casting so adjacent large integer IDs stay distinct.
    classes, indices = np.unique(labels, return_inverse=True)
    if classes.size != 2:
        raise ValueError("Expected exactly two classes")
    return classes, indices.astype(float)
