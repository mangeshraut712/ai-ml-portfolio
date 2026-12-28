from __future__ import annotations

import numpy as np

from mlfs.decision_tree import DecisionTreeClassifier


def test_decision_tree_keeps_string_labels() -> None:
    X = np.array([[0.0], [1.0], [0.1], [1.1]])
    y = np.array(["cat", "dog", "cat", "dog"])
    pred = DecisionTreeClassifier(max_depth=1).fit(X, y).predict(X)
    assert list(pred) == ["cat", "dog", "cat", "dog"]


def test_missing_rows_cannot_make_an_impure_split_look_perfect() -> None:
    y = np.array([0, 1, 0, 0])
    for value in (1.0, np.nan):
        X = np.array([[0, 0], [1, 1], [value, 0], [value, 0]])
        tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
        assert tree.root_.feature == 1
        np.testing.assert_array_equal(tree.predict(X), y)


def test_missing_rows_form_the_right_child_even_without_larger_values() -> None:
    X = np.array([[2], [np.nan], [2], [np.nan]])
    y = np.array(["known", "missing", "known", "missing"])
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert tree.root_.threshold == 2
    np.testing.assert_array_equal(tree.predict(X), y)
    assert tree.predict([[np.nan]])[0] == "missing"
