"""Target alignment and binary logistic loss encoding."""

import numpy as np


def aligned_targets(y: np.ndarray, n: int) -> np.ndarray:
    labels = np.asarray(y)
    if labels.shape not in ((n,), (n, 1)):
        raise ValueError("Expected one class label per sample")
    return labels.reshape(-1)


def encode_binary_targets(y: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    labels = aligned_targets(y, n)
    if labels.dtype.kind == "O":
        # Keep arbitrary-precision integer IDs intact, even beyond float range.
        valid = all(
            (isinstance(v, (int, np.integer, np.bool_)) and not isinstance(v, np.timedelta64))
            or (isinstance(v, (float, np.floating)) and np.isfinite(v))
            for v in labels
        )
    else:
        valid = labels.dtype.kind in "biuf" and np.isfinite(labels).all()
    if not valid:
        raise ValueError("Expected finite numeric class labels")
    # Encode before casting so adjacent large integer IDs stay distinct.
    classes, indices = np.unique(labels, return_inverse=True)
    if classes.size != 2:
        raise ValueError("Expected exactly two classes")
    return classes, indices.astype(float)
