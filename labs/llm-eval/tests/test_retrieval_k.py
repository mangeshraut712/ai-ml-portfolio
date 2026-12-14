from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

from eval_metrics.retrieval import ndcg_at_k, recall_at_k


def test_recall_and_ndcg_reject_non_positive_k() -> None:
    retrieved = ["d1", "d2", "d3", "d4"]
    relevant = ["d3"]
    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(relevant, retrieved, -1)
    with pytest.raises(ValueError, match="positive integer"):
        ndcg_at_k(relevant, retrieved, 0)
    assert recall_at_k(relevant, retrieved, 1) == 0.0
    assert recall_at_k(relevant, retrieved, 3) == 1.0


def test_ndcg_ignores_duplicate_retrieved_docs() -> None:
    assert ndcg_at_k(["a"], ["a", "a"], 2) == 1.0
    assert ndcg_at_k(["a", "b"], ["a", "a", "b"], 3) <= 1.0


def test_recall_uses_distinct_relevant_ids_without_expanding_top_k() -> None:
    relevant = ["a", "a", "b"]
    assert recall_at_k(relevant, ["a", "a", "b"], 2) == 0.5
    assert recall_at_k(relevant, ["b"], 1) == 0.5
    assert recall_at_k(relevant, ["a", "b"], 2) == 1.0
    assert recall_at_k([], ["a"], 1) == 0.0
