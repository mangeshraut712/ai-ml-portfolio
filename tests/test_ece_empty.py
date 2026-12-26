from __future__ import annotations

import numpy as np
import pytest

from mlfs.calibration import expected_calibration_error


def test_expected_calibration_error_rejects_empty_and_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        expected_calibration_error(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="same length"):
        expected_calibration_error(np.array([1.0, 0.0, 1.0]), np.array([0.9, 0.1]))
    assert expected_calibration_error(
        np.array([1.0, 0.0]), np.array([1.0, 0.0])
    ) == pytest.approx(0.0)


@pytest.mark.parametrize("invalid", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_expected_calibration_error_rejects_invalid_probabilities(invalid) -> None:
    with pytest.raises(ValueError, match=r"probabilities.*\[0, 1\]"):
        expected_calibration_error(np.array([1, 0]), np.array([1.0, invalid]))


@pytest.mark.parametrize(
    "n_bins", [0, -1, 1.5, True, np.bool_(False), np.timedelta64(1, "D")]
)
def test_expected_calibration_error_rejects_invalid_bin_counts(n_bins) -> None:
    with pytest.raises(ValueError, match="n_bins must be a positive integer"):
        expected_calibration_error(np.array([1]), np.array([0.0]), n_bins=n_bins)


@pytest.mark.parametrize("n_bins", [1, np.int64(1)])
def test_one_bin_measures_the_full_calibration_gap(n_bins) -> None:
    assert expected_calibration_error(
        np.array([1]), np.array([0.0]), n_bins=n_bins
    ) == pytest.approx(1.0)
