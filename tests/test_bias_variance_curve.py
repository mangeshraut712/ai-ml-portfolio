"""Degree sweep in mlfs.bias_variance."""

import numpy as np

from mlfs.bias_variance import bias_variance_curve, make_toy_regression, poly_features


def test_toy_regression_is_seeded_and_on_a_grid():
    X1, y1 = make_toy_regression(n=20, seed=4)
    X2, y2 = make_toy_regression(n=20, seed=4)
    np.testing.assert_array_equal(y1, y2)
    assert X1.shape == (20, 1)
    assert X1[0, 0] == -1.0 and X1[-1, 0] == 1.0


def test_poly_features_stack_powers_in_order():
    X = np.array([[2.0], [3.0]])
    np.testing.assert_array_equal(poly_features(X, 3), [[2, 4, 8], [3, 9, 27]])


def test_curve_reports_one_row_per_requested_degree():
    rows = bias_variance_curve([1, 5])
    assert [r["degree"] for r in rows] == [1, 5]
    assert all(r["train_mse"] >= 0 and r["test_mse"] >= 0 for r in rows)


def test_higher_degree_fits_the_sine_better_than_a_line():
    rows = {r["degree"]: r for r in bias_variance_curve([1, 5])}
    # A straight line cannot follow sin(2 pi x); degree 5 can.
    assert rows[5]["train_mse"] < rows[1]["train_mse"]


def test_an_empty_degree_list_is_an_empty_sweep():
    assert bias_variance_curve([]) == []


def test_default_sweep():
    assert [r["degree"] for r in bias_variance_curve()] == [1, 2, 3, 5, 8, 12]


def test_integer_measurements_are_promoted_before_taking_powers():
    for dtype, values in [(np.uint8, [16, 32, 64]), (np.int16, [-512, 256, 0])]:
        X = np.array(values, dtype=dtype)[:, None]
        expected = [[v, v**2, v**3] for v in values]
        np.testing.assert_array_equal(poly_features(X, 3), expected)
        np.testing.assert_array_equal(X[:, 0], values)


def test_half_precision_features_do_not_overflow_before_promotion():
    X = np.array([[300], [-300]], dtype=np.float16)
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(poly_features(X, 2), [[300, 90000], [-300, 90000]])
