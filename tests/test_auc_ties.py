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

@pytest.mark.parametrize(
    "scores",
    [
        [np.uint64(0), np.uint64(2**64 - 1)],
        [np.int64(-(2**63)), np.int64(0)],
        [np.uint64(2**63), np.uint64(2**63 + 1)],
        [np.int64(2**63 - 1), np.uint64(2**63)],
        [np.bool_(False), np.bool_(True)],
        [Decimal("0.1"), 0.8],
        [Decimal("0.1"), Fraction(4, 5)],
        [np.longdouble("0.1"), Decimal("0.8")],
        [Decimal("1.00000000000000000000000000001"),
         Decimal("1.00000000000000000000000000002")],
    ],
    ids=("object-uint64", "object-int64-min", "adjacent-uint64", "mixed-int64-uint64", "object-bool",
         "decimal-float", "decimal-fraction", "longdouble-decimal", "decimal-precision"),
)
def test_roc_ranks_mixed_object_scores_without_loss(scores) -> None:
    scores = np.array(scores, dtype=object)
    y = np.array([0, 1])
    fpr, tpr = roc_curve(y, scores)
    np.testing.assert_array_equal(fpr, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(tpr, [0.0, 1.0, 1.0])
    assert roc_auc_score(y, scores) == pytest.approx(1.0)
    assert roc_auc_score(y, scores[::-1]) == pytest.approx(0.0)


def test_roc_mixed_exact_ties_form_one_threshold() -> None:
    scores = np.array([Decimal("0.5"), np.float32(0.5), Fraction(1, 4), 0.25], dtype=object)
    y = np.array([1, 0, 1, 0])
    fpr, tpr = roc_curve(y, scores)
    np.testing.assert_array_equal(fpr, [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(tpr, [0.0, 0.5, 1.0])
    assert roc_auc_score(y, scores) == pytest.approx(0.5)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_roc_separates_extreme_finite_scores_without_overflow(dtype) -> None:
    limit = np.finfo(dtype).max
    scores = np.array([-limit, limit], dtype=dtype)
    labels = np.array([0, 1])
    with np.errstate(over="raise"):
        assert roc_auc_score(labels, scores) == 1.0
        assert roc_auc_score(labels, scores[::-1]) == 0.0


def test_roc_groups_equal_extreme_scores_as_one_threshold() -> None:
    scores = np.full(2, np.finfo(np.float32).max, dtype=np.float32)
    with np.errstate(over="raise"):
        assert roc_auc_score(np.array([0, 1]), scores) == 0.5
