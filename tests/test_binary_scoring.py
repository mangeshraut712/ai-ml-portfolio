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
