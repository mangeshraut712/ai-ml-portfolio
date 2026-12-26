import numpy as np
import pytest

from mlfs.knn import KNNClassifier


def test_knn_rejects_training_input_without_a_feature_axis():
    with pytest.raises(ValueError, match="2-dimensional"):
        KNNClassifier(k=1).fit([0, 2], ["first", "second"])


@pytest.mark.parametrize(
    "X",
    (
        [0, 2],
        [[0], [2]],
    ),
)
def test_knn_does_not_broadcast_underspecified_predictions(X):
    model = KNNClassifier(k=1).fit([[0, 0], [2, 2]], ["first", "second"])

    with pytest.raises(ValueError, match="2-dimensional|number of features"):
        model.predict(X)


def test_knn_predicts_when_feature_shape_matches():
    model = KNNClassifier(k=1).fit([[0, 0], [2, 2]], ["first", "second"])

    np.testing.assert_array_equal(
        model.predict([[0, 0.25], [2, 1.75]]), ["first", "second"]
    )


def test_predict_before_fit_reports_missing_training():
    with pytest.raises(ValueError, match="fit"):
        KNNClassifier(k=1).predict([[1.0]])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_knn_rejects_nonfinite_training_features_before_refit(value):
    model = KNNClassifier(k=1).fit([[0, 0], [10, 10]], ["A", "B"])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[0, 0], [10, value]], ["B", "A"])
    np.testing.assert_array_equal(model.predict([[0, 0], [10, 10]]), ["A", "B"])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_knn_rejects_nonfinite_query_features(value):
    model = KNNClassifier(k=1).fit([[0, 0], [10, 10]], ["A", "B"])
    with pytest.raises(ValueError, match="finite"):
        model.predict([[0, 0], [10, value]])
