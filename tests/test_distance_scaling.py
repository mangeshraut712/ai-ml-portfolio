import numpy as np
import pytest

from mlfs.knn import KNNClassifier
from mlfs.kmeans import KMeans


@pytest.mark.parametrize("scale", [1.0, 1e-180, 1e180])
@pytest.mark.parametrize("direction", [[1.0], [3.0, -4.0]])
def test_nearest_samples_and_centers_are_invariant_to_scale(scale, direction):
    unit = np.asarray(direction) * scale
    training = np.array([4.0, 1.0])[:, None] * unit
    queries = np.array([0.0, 5.0])[:, None] * unit
    with np.errstate(over="raise", under="raise", invalid="raise"):
        knn = KNNClassifier(k=1).fit(training, ["far", "near"])
        kmeans = KMeans(n_clusters=2, n_iter=3, seed=0).fit(training)
        np.testing.assert_array_equal(knn.predict(queries), ["near", "far"])
        np.testing.assert_array_equal(kmeans.centroids_[kmeans.predict(queries)], training[::-1])


def test_true_distance_ties_keep_training_order():
    training = np.array([[3, 4], [0, 5]], dtype=float)
    model = KNNClassifier(k=1).fit(training, ["first", "second"])
    assert model.predict([[0, 0]]).tolist() == ["first"]
