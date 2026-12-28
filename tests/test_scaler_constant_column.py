"""Scalers must survive constant columns without dividing by zero."""

from __future__ import annotations

import numpy as np

from mlfs.preprocessing import MinMaxScaler, StandardScaler


def test_standard_scaler_constant_column_maps_to_zero() -> None:
    X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0]])
    scaler = StandardScaler().fit(X)
    # std == 0 is replaced by 1.0 so the transform stays finite.
    assert scaler.scale_[1] == 1.0
    Z = scaler.transform(X)
    assert np.all(np.isfinite(Z))
    assert np.allclose(Z[:, 1], 0.0)
    # The informative column is still standardised.
    assert np.allclose(Z[:, 0].mean(), 0.0)
    assert np.allclose(Z[:, 0].std(), 1.0)


def test_minmax_scaler_constant_column_maps_to_zero() -> None:
    X = np.array([[2.0, 5.0], [4.0, 5.0], [6.0, 5.0]])
    scaler = MinMaxScaler().fit(X)
    # max - min == 0 is replaced by 1.0 so the transform stays finite.
    assert scaler.range_[1] == 1.0
    Z = scaler.transform(X)
    assert np.all(np.isfinite(Z))
    assert np.allclose(Z[:, 1], 0.0)
    assert np.allclose(Z[:, 0], [0.0, 0.5, 1.0])


def test_standard_scaler_constant_decimal_column_has_unit_scale() -> None:
    X = np.array([[0.1, 1.0], [0.1, 2.0], [0.1, 3.0]])
    scaler = StandardScaler().fit(X)
    assert scaler.scale_[0] == 1.0
    np.testing.assert_allclose(scaler.transform(X)[:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(scaler.transform([[0.2, 2.0]])[0, 0], 0.1)
    np.testing.assert_allclose(scaler.transform(X)[:, 1].std(), 1.0)


def test_standard_scaler_keeps_a_tiny_but_real_spread() -> None:
    X = np.array([[1.0], [1.0 + 1e-12], [1.0 - 1e-12]])
    scaler = StandardScaler().fit(X)
    assert 0 < scaler.scale_[0] < 1e-11
    np.testing.assert_allclose(scaler.transform(X).std(axis=0), [1.0])


def test_constant_timestamp_preserves_held_out_difference() -> None:
    timestamp = 1.7e18 + 512
    X = np.full((3, 1), timestamp)
    scaler = StandardScaler().fit(X)
    np.testing.assert_array_equal(scaler.transform(X), np.zeros_like(X))
    np.testing.assert_array_equal(scaler.transform([[timestamp + 256]]), [[256.0]])


def test_standard_scaler_centers_between_adjacent_floats() -> None:
    X = np.array([[1e16, 2.0], [1e16 + 2, 4.0]])
    scaler = StandardScaler().fit(X)
    np.testing.assert_allclose(scaler.transform(X), [[-1, -1], [1, 1]])
    np.testing.assert_allclose(scaler.transform([[1e16 + 4, 3.0]]), [[3, 0]])
    np.testing.assert_allclose(scaler.fit_transform([[1.0], [3.0]]), [[-1], [1]])


def test_standard_scaler_preserves_adjacent_values_across_scales() -> None:
    low = np.array([1e308, 1e-200, -1e200])
    X = np.stack([low, np.nextafter(low, np.inf)])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scaler = StandardScaler().fit(X)
        np.testing.assert_allclose(scaler.transform(X), [[-1] * 3, [1] * 3])
        np.testing.assert_array_equal(scaler.scale_, (X[1] - X[0]) / 2)
