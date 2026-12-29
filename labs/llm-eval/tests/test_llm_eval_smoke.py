"""Smoke tests for LLM Evaluation Lab metrics + pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

from eval_metrics.faithfulness import faithfulness_score, hallucination_on_unanswerable
from eval_metrics.retrieval import mrr, ndcg_at_k, recall_at_k
from ingest import load_corpus
from paths import CORPUS_DIR, GOLD_DIR
from retrieve import TfidfRetriever


def test_recall_mrr_ndcg():
    rel = ["doc_1"]
    retrieved = ["doc_0", "doc_1", "doc_2"]
    assert recall_at_k(rel, retrieved, 3) == 1.0
    assert mrr(rel, retrieved) == 0.5
    assert ndcg_at_k(rel, retrieved, 3) > 0


def test_faithfulness_and_hallucination():
    assert faithfulness_score("I don't know", []) == 1.0
    assert hallucination_on_unanswerable("Paris is the capital.") is True
    assert hallucination_on_unanswerable("I don't know") is False


def test_retriever_finds_sarvam_doc():
    docs = load_corpus(CORPUS_DIR / "indic_ai_faq.md")
    retriever = TfidfRetriever(docs)
    hits = retriever.search("What is Sarvam AI?", top_k=3)
    assert hits
    assert any("Sarvam" in h.title or "Sarvam" in h.text for h in hits)


def test_faq_preamble_does_not_shift_gold_document_ids(tmp_path):
    source = CORPUS_DIR / "indic_ai_faq.md"
    expected = load_corpus(source)
    assert len(expected) == 10
    assert (expected[1].doc_id, expected[1].title) == ("doc_1", "Bulbul TTS")
    path = tmp_path / "faq.md"
    for prefix in ("<!-- revision -->\n", "Introductory text\n\n", "\ufeff"):
        path.write_text(prefix + source.read_text(encoding="utf-8"), encoding="utf-8")
        assert load_corpus(path) == expected


def test_headingless_corpus_keeps_single_document(tmp_path):
    path = tmp_path / "plain.md"
    path.write_text("Title\nBody", encoding="utf-8")
    doc, = load_corpus(path)
    assert (doc.doc_id, doc.title, doc.text) == ("doc_0", "Title", "Title. Body")


def test_ndcg_answers_are_supported_by_their_cited_faq_passage():
    docs = {d.doc_id: d.text.lower() for d in load_corpus(CORPUS_DIR / "indic_ai_faq.md")}
    gold = (GOLD_DIR / "qa.jsonl").read_text(encoding="utf-8").splitlines()
    rows = {row["id"]: row for row in map(json.loads, filter(str.strip, gold))}
    for key in ("q5", "q15"):
        evidence = " ".join(docs[doc_id] for doc_id in rows[key]["relevant_doc_ids"])
        answer = rows[key]["answer"].lower()
        assert "ndcg" in evidence
        terms = ("recall@k", "mrr", "ndcg") if key == "q5" else ("graded relevance", "rank", "discount")
        for term in terms:
            assert term in answer, f"{key} answer lacks {term!r}"
            assert term in evidence, f"{key} citation lacks {term!r}"
