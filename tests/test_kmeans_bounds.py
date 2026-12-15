"""KMeans input-size checks."""
from __future__ import annotations

import numpy as np
import pytest

from mlfs.kmeans import KMeans


def test_kmeans_rejects_more_clusters_than_rows():
    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="cannot exceed the number of samples"):
        KMeans(n_clusters=3, seed=0).fit(X)


def test_kmeans_rejects_non_positive_cluster_count():
    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="positive integer"):
        KMeans(n_clusters=0, seed=0).fit(X)


@pytest.mark.parametrize(("training_width", "query_width"), [(2, 1), (1, 2)])
def test_kmeans_predict_rejects_broadcastable_feature_widths(training_width, query_width):
    X = np.arange(4 * training_width, dtype=float).reshape(4, training_width)
    model = KMeans(n_clusters=2, seed=0).fit(X)
    with pytest.raises(ValueError, match="same number of features"):
        model.predict(np.zeros((2, query_width)))


@pytest.mark.parametrize("X", [np.array([0.0, 1.0]), np.empty((2, 0))])
def test_kmeans_fit_requires_a_feature_matrix(X):
    with pytest.raises(ValueError, match="2-D array with at least one feature"):
        KMeans(n_clusters=2).fit(X)


def test_predict_before_fit_reports_missing_training():
    with pytest.raises(ValueError, match="fit"):
        KMeans(n_clusters=1).predict([[1.0]])
