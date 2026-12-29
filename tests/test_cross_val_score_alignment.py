"""Cross-validation must not score misaligned features and targets."""

import numpy as np
import pytest

from mlfs.model_selection import cross_val_score


class EchoFeatureClassifier:
    def fit(self, X, y):
        np.testing.assert_array_equal(X[:, 0], y)

    def predict(self, X):
        return X[:, 0]


@pytest.mark.parametrize("n_targets", [5, 7])
def test_cross_val_score_rejects_inconsistent_sample_counts(n_targets):
    X = np.arange(6).reshape(-1, 1)
    y = np.arange(n_targets)
    created = []

    def factory():
        created.append(True)
        return EchoFeatureClassifier()

    with pytest.raises(ValueError, match=r"X and y must have the same number of samples"):
        cross_val_score(factory, X, y, n_splits=3)
    assert not created


def test_cross_val_score_keeps_aligned_samples_across_folds():
    y = np.arange(6)
    X = y.reshape(-1, 1)
    np.testing.assert_array_equal(
        cross_val_score(EchoFeatureClassifier, X, y, n_splits=3),
        np.ones(3),
    )


def test_cross_val_score_uses_empty_error_recorder_instead_of_accuracy():
    class OffsetClassifier(EchoFeatureClassifier):
        def predict(self, X):
            return super().predict(X) + 1

    class ErrorRecorder(list):
        def __call__(self, actual, predicted):
            error = np.mean(predicted - actual)
            self.append(error)
            return error

    y = np.arange(6)
    recorder = ErrorRecorder()
    scores = cross_val_score(
        OffsetClassifier, y[:, None], y, n_splits=3, scoring=recorder
    )
    np.testing.assert_array_equal(scores, np.ones(3))
    np.testing.assert_array_equal(recorder, scores)


def test_invalid_scorer_fails_before_creating_a_model():
    y = np.arange(6)
    with pytest.raises(TypeError, match="scoring must be callable or None"):
        cross_val_score(
            lambda: pytest.fail("model created before scorer validation"),
            y[:, None],
            y,
            scoring=False,
        )
