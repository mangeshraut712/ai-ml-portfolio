"""Compare both rankings over the same candidate pool, offline."""

from __future__ import annotations

import json

from eval_metrics.retrieval import mrr, ndcg_at_k, recall_at_k
from ingest import load_corpus
from paths import CORPUS_DIR, GOLD_DIR
from rerank import BM25Reranker
from retrieve import TfidfRetriever


def score(relevant: list[str], ranking: list[str], k: int) -> dict[str, float]:
    return {
        "Recall": recall_at_k(relevant, ranking, k),
        "MRR": mrr(relevant, ranking[:k]),
        "nDCG": ndcg_at_k(relevant, ranking, k),
    }


def compare(k: int, candidates: int = 5) -> list[dict]:
    docs = load_corpus(CORPUS_DIR / "indic_ai_faq.md")
    if not 1 <= k <= candidates <= len(docs):
        raise ValueError("Require 1 <= k <= candidates <= corpus size")
    retriever = TfidfRetriever(docs)
    reranker = BM25Reranker(docs)
    rows = []
    for line in (GOLD_DIR / "qa.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        question, relevant = item["question"], item["relevant_doc_ids"]
        hits = retriever.search(question, top_k=candidates)
        before = [h.doc_id for h in hits[:k]]
        after = [h.doc_id for h in reranker.rerank(question, hits, top_k=k)]
        rows.append({
            "id": item["id"], "question": question, "relevant": relevant,
            "TF-IDF": before, "Fusion": after,
            "baseline": score(relevant, before, k), "reranked": score(relevant, after, k),
        })
    return rows
