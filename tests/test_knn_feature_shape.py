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


def test_knn_keeps_training_features_and_labels_when_input_buffers_are_reused():
    features = np.array([[0.0], [10.0]])
    labels = np.array([["near"], ["far"]])
    model = KNNClassifier(k=1).fit(features, labels)
    features[0, 0] = 20
    np.testing.assert_array_equal(model.predict([[0.0]]), ["near"])
    labels[1, 0] = "new"
    np.testing.assert_array_equal(model.predict([[10.0]]), ["far"])


@pytest.mark.parametrize("features, labels", [
    (np.empty((0, 1)), []),
    (np.empty((2, 0)), [1, 2]),
    (np.ones((2, 1)), [[1, 2], [3, 4]]),
    (np.ones((4, 1)), [[1, 2], [3, 4]]),
])
def test_knn_rejects_unusable_refit_before_replacing_neighbors(features, labels):
    model = KNNClassifier(k=1).fit([[0], [10]], ["A", "B"])
    with pytest.raises(ValueError):
        model.fit(features, labels)
    np.testing.assert_array_equal(model.predict([[0], [10]]), ["A", "B"])


@pytest.mark.parametrize("features", [[], np.empty((0, 1)), np.empty((2, 0))])
def test_empty_training_inputs_have_a_consistent_error(features):
    with pytest.raises(ValueError, match="Training data must not be empty"):
        KNNClassifier().fit(features, [])


def test_valid_refit_replaces_neighbors_and_survives_another_failed_fit():
    model = KNNClassifier(k=1).fit([[0], [10]], ["A", "B"])
    with pytest.raises(ValueError):
        model.fit([], [])
    features = np.array([[10.0], [0.0]])
    labels = np.array(["C", "D"])
    model.fit(features, labels)
    np.testing.assert_array_equal(model.predict([[0], [10]]), ["D", "C"])
    features[:] = 0
    labels[:] = "X"
    with pytest.raises(ValueError):
        model.fit([[0], [10]], ["E"])
    np.testing.assert_array_equal(model.predict([[0], [10]]), ["D", "C"])
