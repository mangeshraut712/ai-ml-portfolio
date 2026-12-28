"""Binary scoring should not depend on the SVM's negative class ID."""

import numpy as np
import pytest

from mlfs.calibration import brier_score, expected_calibration_error
from mlfs.metrics import accuracy, precision_recall_f1
from mlfs.svm import LinearSVM


@pytest.mark.parametrize("negative", [-1, 0])
def test_scoring_counts_both_kinds_of_svm_error(negative):
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([negative, negative, 1, 1])
    pred = LinearSVM().fit(x, y).predict(x[[0, 2, 1, 3]])
    assert accuracy(y, pred) == 0.5
    assert precision_recall_f1(y, pred) == (0.5, 0.5, 0.5)


@pytest.mark.parametrize("metric", [brier_score, expected_calibration_error])
def test_signed_calibration_uses_positive_class_probabilities(metric):
    assert metric([-1, 1], [0, 1]) == 0
    assert metric([-1, -1], [0, 0]) == 0
    assert metric([-1, 1], [0.2, 0.9]) == pytest.approx(metric([0, 1], [0.2, 0.9]))


@pytest.mark.parametrize("metric", [precision_recall_f1, brier_score, expected_calibration_error])
@pytest.mark.parametrize("labels", [[-1, 0, 1], [1, 2, 1], [0, np.nan, 1], [0, 0.5, 1]])
def test_unsupported_target_encodings_are_rejected(metric, labels):
    with pytest.raises(ValueError, match="binary"):
        metric(labels, [0, 1, 1])


def test_predictions_must_share_the_target_encoding():
    with pytest.raises(ValueError, match="binary"):
        precision_recall_f1([-1, 1], [0, 1])
    with pytest.raises(ValueError, match="binary"):
        precision_recall_f1([0, 1], [0, 2])
    assert precision_recall_f1([1, 1], [-1, 1]) == pytest.approx((1, 0.5, 2 / 3))


@pytest.mark.parametrize("negative", [-1, 0])
def test_numeric_object_labels_work_for_targets_and_predictions(negative):
    target = np.array([negative, np.uint8(1), negative, 1.0], dtype=object)
    prediction = np.array([negative, 1, 1, negative], dtype=object)
    assert precision_recall_f1(target, prediction) == (0.5, 0.5, 0.5)
    assert brier_score(target, [0, 1, 0, 1]) == 0
    assert expected_calibration_error(target, [0, 1, 0, 1]) == 0


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_unsigned_maximum_is_not_a_signed_negative_label(dtype):
    bad = np.array([np.iinfo(dtype).max, 1], dtype=dtype)
    for metric in (precision_recall_f1, brier_score, expected_calibration_error):
        with pytest.raises(ValueError, match="binary"):
            metric(bad, [1, 1])
    with pytest.raises(ValueError, match="binary"):
        precision_recall_f1([-1, 1], bad)
    assert precision_recall_f1([-1, 1], np.ones(2, dtype=dtype)) == pytest.approx(
        (0.5, 1, 2 / 3)
    )


@pytest.mark.parametrize("invalid", [None, "1", 0.5, np.nan, np.uint8(255), [1]])
def test_object_labels_are_not_coerced_to_binary(invalid):
    with pytest.raises(ValueError, match="binary"):
        brier_score(np.array([0, invalid], dtype=object), [0, 1])


@pytest.mark.parametrize("invalid", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_brier_requires_probabilities(invalid):
    with pytest.raises(ValueError, match="finite probabilities"):
        brier_score([0, 1], [invalid, 1.0])


@pytest.mark.parametrize(("n_bins", "index"), [(3, 1), (10, 3), (10, 6), (10, 7), (20, 17)])
def test_ece_assigns_decimal_edges_to_the_upper_bin(n_bins, index):
    edge = index / n_bins
    lower = np.nextafter(edge, 0.0)
    upper = np.nextafter(edge, 1.0)
    assert expected_calibration_error([0, 1], [lower, edge], n_bins) == pytest.approx(0.5)
    assert expected_calibration_error([0, 1], [edge, upper], n_bins) == pytest.approx(abs(0.5 - edge))
