"""Shared label handling for binary classification and calibration scores."""

import numpy as np


def positive_masks(*labels: np.ndarray) -> tuple[np.ndarray, ...]:
    """Use 1 as positive and require one consistent negative label across inputs."""
    numeric = all(y.dtype.kind in "biuf" for y in labels)
    if numeric:
        for negative in (0, -1):
            if all(np.all((y == negative) | (y == 1)) for y in labels):
                return tuple(y == 1 for y in labels)
    raise ValueError("binary labels must use either 0 and 1 or -1 and 1 consistently")
