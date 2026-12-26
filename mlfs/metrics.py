"""Classification / ranking metrics including ROC-AUC."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from numbers import Rational

import numpy as np

from ._binary import positive_masks


def _as_1d_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    if yt.size == 0 or yp.size == 0:
        raise ValueError("y_true and y_pred must be non-empty")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred must have the same length, got {yt.shape} and {yp.shape}")
    return yt, yp


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _as_1d_pair(y_true, y_pred)
    return float(np.mean(yt == yp))


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Score class 1 using consistent 0/1 or -1/1 labels."""
    actual, predicted = positive_masks(*_as_1d_pair(y_true, y_pred))
    tp = np.sum(predicted & actual)
    fp = np.sum(predicted & ~actual)
    fn = np.sum(~predicted & actual)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    )
    return float(precision), float(recall), float(f1)


def roc_curve(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return FPR, TPR arrays for descending finite score thresholds."""
    y_true = np.asarray(y_true).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    if y_true.size == 0 or scores.size == 0:
        raise ValueError("y_true and scores must be non-empty")
    if y_true.shape != scores.shape:
        raise ValueError("y_true and scores must have the same length")
    if not np.all(np.isin(y_true, (0, 1))):
        raise ValueError("roc_curve requires binary labels 0 and 1")
    y = y_true.astype(int)
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("roc_curve requires both classes in y_true")
    if scores.dtype.kind == "O":
        # Normalize NumPy scalar comparisons and preserve exact score values.
        keys = []
        for score in scores:
            if isinstance(score, (np.integer, np.bool_)):
                key = int(score)
            elif isinstance(score, Rational):
                key = Fraction(int(score.numerator), int(score.denominator))
            elif isinstance(score, Decimal):
                if not score.is_finite():
                    raise ValueError("scores must be finite")
                key = score
            else:
                if not np.isfinite(score):
                    raise ValueError("scores must be finite")
                key = (
                    Fraction(*score.as_integer_ratio())
                    if isinstance(score, (float, np.floating))
                    else score
                )
            keys.append(key)
        # Negation can overflow fixed-width scalars or round Decimals.
        order = sorted(range(scores.size), key=keys.__getitem__, reverse=True)
        sorted_keys = [keys[i] for i in order]
        distinct = np.flatnonzero([
            left != right for left, right in zip(sorted_keys, sorted_keys[1:])
        ])
    else:
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores must be finite")
        # Bitwise inversion reverses integral order without overflow or a float cast.
        sort_key = ~scores if scores.dtype.kind in "biu" else -scores
        order = np.argsort(sort_key, kind="stable")
        # Compare neighbors directly: subtracting opposite finite extremes can overflow.
        ranked = scores[order]
        distinct = np.flatnonzero(ranked[:-1] != ranked[1:])
    y = y[order]
    # One ROC point per distinct threshold; compare object keys rather than
    # subtracting incompatible numeric types.
    last_of_each_score = np.r_[distinct, y.size - 1]
    tps = np.cumsum(y == 1)[last_of_each_score]
    fps = np.cumsum(y == 0)[last_of_each_score]
    tpr = tps / positives
    fpr = fps / negatives
    return np.concatenate([[0.0], fpr]), np.concatenate([[0.0], tpr])


def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    # NumPy 2.0 renamed trapz -> trapezoid
    trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trap(tpr, fpr))


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr = roc_curve(y_true, scores)
    return auc(fpr, tpr)
