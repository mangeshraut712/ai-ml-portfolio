"""Shared label handling for binary classification and calibration scores."""

from decimal import Decimal
from numbers import Real

import numpy as np


_LABEL_ERROR = "binary labels must use either 0 and 1 or -1 and 1 consistently"


def _object_label(value: object) -> int:
    # Validate before narrowing so strings, fractions and large integers cannot
    # turn into valid labels through coercion or overflow.
    if isinstance(value, np.generic):
        if value.dtype.kind not in "biuf":
            raise ValueError(_LABEL_ERROR)
        value = value.item()
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(_LABEL_ERROR)
    if not isinstance(value, (Real, Decimal)) or value not in (0, 1, -1):
        raise ValueError(_LABEL_ERROR)
    return int(value)


def positive_masks(*labels: np.ndarray) -> tuple[np.ndarray, ...]:
    """Use 1 as positive and require one consistent negative label across inputs."""
    masks = []
    has_zero = has_minus_one = False
    for y in labels:
        if y.dtype.kind == "O":
            values = map(_object_label, y.flat)
            y = np.fromiter(values, dtype=np.int8, count=y.size).reshape(y.shape)
        if y.dtype.kind not in "biuf":
            raise ValueError(_LABEL_ERROR)

        positive = y == 1
        zero = y == 0
        # Never compare an unsigned array against a negative scalar.
        minus_one = y == -1 if y.dtype.kind in "if" else False
        if not np.all(positive | zero | minus_one):
            raise ValueError(_LABEL_ERROR)
        has_zero |= bool(np.any(zero))
        has_minus_one |= bool(np.any(minus_one))
        if has_zero and has_minus_one:
            raise ValueError(_LABEL_ERROR)
        masks.append(positive)
    return tuple(masks)
