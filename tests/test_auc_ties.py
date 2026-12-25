from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from mlfs.metrics import roc_auc_score, roc_curve


def test_all_tied_scores_give_half_regardless_of_order() -> None:
    scores = np.array([0.5, 0.5])
    assert roc_auc_score(np.array([1, 0]), scores) == pytest.approx(0.5)
    assert roc_auc_score(np.array([0, 1]), scores) == pytest.approx(0.5)


def test_partial_ties_count_half() -> None:
    # pairs: (0.9 vs 0.4) win, (0.9 vs 0.1) win, (0.4 vs 0.4) tie, (0.4 vs 0.1) win -> 3.5 / 4
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.4, 0.4, 0.1])
    assert roc_auc_score(y, scores) == pytest.approx(0.875)
    assert roc_auc_score(y[::-1], scores[::-1]) == pytest.approx(0.875)


def test_roc_curve_has_one_point_per_distinct_score() -> None:
    fpr, tpr = roc_curve(np.array([1, 0, 1, 0]), np.array([0.8, 0.8, 0.3, 0.3]))
    np.testing.assert_allclose(fpr, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(tpr, [0.0, 0.5, 1.0])


@pytest.mark.parametrize(
    "scores",
    (
        np.array([0, 255], dtype=np.uint8),
        np.array([0, 2**64 - 1], dtype=np.uint64),
        np.array([-(2**63), 2**63 - 1], dtype=np.int64),
        np.array([False, True]),
    ),
    ids=("uint8", "uint64", "int64-extremes", "boolean"),
)
def test_integral_scores_are_ranked_without_negation(scores: np.ndarray) -> None:
    y = np.array([0, 1])
    fpr, tpr = roc_curve(y, scores)
    np.testing.assert_array_equal(fpr, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(tpr, [0.0, 1.0, 1.0])
    assert roc_auc_score(y, scores) == pytest.approx(1.0)


@pytest.mark.parametrize("invalid_score", (np.nan, np.inf, -np.inf), ids=("nan", "posinf", "neginf"))
@pytest.mark.parametrize("metric", (roc_curve, roc_auc_score))
def test_roc_rejects_nonfinite_scores(metric, invalid_score: float) -> None:
    y = np.array([0, 1])
    scores = np.array([0.1, invalid_score])
    with pytest.raises(ValueError, match="scores must be finite"):
        metric(y, scores)


@pytest.mark.parametrize(
    "scores",
    [
        np.array([0.1, 0.9], dtype=object),
        np.array([2**100, 2**100 + 1], dtype=object),
        np.array([10**400, 10**400 + 1], dtype=object),
        np.array([-10**400, -10**400 + 1], dtype=object),
        np.array([Fraction(10**400, 3), Fraction(10**400, 2)], dtype=object),
        np.array([Decimal("1e400"), Decimal("1.1e400")], dtype=object),
    ],
    ids=("floats", "large-int", "huge-int", "negative-huge-int", "fraction", "decimal"),
)
def test_roc_preserves_exact_finite_object_scores(scores: np.ndarray) -> None:
    y = np.array([0, 1])
    fpr, tpr = roc_curve(y, scores)
    np.testing.assert_array_equal(fpr, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(tpr, [0.0, 1.0, 1.0])
    assert roc_auc_score(y, scores) == pytest.approx(1.0)
    assert roc_auc_score(y, scores[::-1]) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "invalid_score",
    [np.nan, np.inf, -np.inf, Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-Infinity")],
    ids=("nan", "posinf", "neginf", "decimal-nan", "decimal-snan", "decimal-posinf", "decimal-neginf"),
)
@pytest.mark.parametrize("metric", (roc_curve, roc_auc_score))
def test_roc_rejects_nonfinite_object_scores(metric, invalid_score) -> None:
    with pytest.raises(ValueError, match="scores must be finite"):
        metric(np.array([0, 1]), np.array([0.1, invalid_score], dtype=object))
