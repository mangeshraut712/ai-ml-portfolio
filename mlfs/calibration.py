"""Calibration metrics (ECE / Brier)."""

from __future__ import annotations

import numpy as np


def brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(proba, dtype=float).reshape(-1)
    if y.size == 0 or p.size == 0:
        raise ValueError("y_true and proba must be non-empty")
    if y.shape != p.shape:
        raise ValueError(f"y_true and proba must have the same length, got {y.shape} and {p.shape}")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> float:
    """Compute ECE for finite probabilities in [0, 1] using a positive bin count."""
    if (
        isinstance(n_bins, (bool, np.timedelta64))
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 1
    ):
        raise ValueError("n_bins must be a positive integer")
    n_bins = int(n_bins)
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(proba, dtype=float).reshape(-1)
    if y.size == 0 or p.size == 0:
        raise ValueError("y_true and proba must be non-empty")
    if y.shape != p.shape:
        raise ValueError(f"y_true and proba must have the same length, got {y.shape} and {p.shape}")
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("proba must contain finite probabilities in [0, 1]")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if not np.any(mask):
            continue
        conf = p[mask].mean()
        acc = y[mask].mean()
        ece += (mask.mean()) * abs(acc - conf)
    return float(ece)
