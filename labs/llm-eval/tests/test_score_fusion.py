import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ingest import Document
from rerank import BM25Reranker
from retrieve import TfidfRetriever


def test_negative_bm25_scores_cannot_reverse_both_rankers():
    texts = ["garden", "garden " * 8, "garden " + "orchard " * 35]
    docs = [Document(str(i), str(i), text) for i, text in enumerate(texts)]
    hits = TfidfRetriever(docs).search("garden", top_k=3)
    reranker = BM25Reranker(docs)
    raw = reranker.bm25.get_scores(["garden"])
    assert max(raw) < 0 and raw[0] > raw[1]
    assert [hit.doc_id for hit in hits[:2]] == ["0", "1"]
    fused = reranker.rerank("garden", hits)
    order = [hit.doc_id for hit in fused]
    assert order.index("0") < order.index("1")
    assert all(0 <= hit.score <= 1 for hit in fused)


@pytest.mark.parametrize("values, expected", [
    ([-2, -2], [0.6, 0.3]),
    ([2, 2], [0.6, 0.3]),
    ([0, 0], [0.6, 0.3]),
    ([-2, 2], [0.6, 0.7]),
    ([1, 2], [0.8, 0.7]),
])
def test_fusion_scale_and_ties(monkeypatch, values, expected):
    docs = [Document("a", "a", "garden"), Document("b", "b", "river")]
    hits = TfidfRetriever(docs).search("garden", top_k=2)
    reranker = BM25Reranker(docs)
    monkeypatch.setattr(reranker.bm25, "get_scores", lambda query: values)
    scores = {hit.doc_id: hit.score for hit in reranker.rerank("garden", hits)}
    assert [scores["a"], scores["b"]] == pytest.approx(expected)
