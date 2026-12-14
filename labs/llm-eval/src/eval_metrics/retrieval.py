"""Retrieval metrics: Recall@k, MRR, nDCG@k."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Fraction of distinct relevant IDs found in the first k ranking slots."""
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    # Each document contributes once, but repeats still occupy ranking slots.
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(rel.intersection(retrieved[:k])) / len(rel)


def mrr(relevant: Sequence[str], retrieved: Sequence[str]) -> float:
    rel = set(relevant)
    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    rel = set(relevant)
    dcg = 0.0
    seen: set[str] = set()
    for i, doc_id in enumerate(retrieved[:k], start=1):
        # A repeated doc must not earn gain twice, or nDCG can exceed 1.
        gain = 1.0 if doc_id in rel and doc_id not in seen else 0.0
        seen.add(doc_id)
        dcg += gain / math.log2(i + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg else 0.0


def aggregate_retrieval(rows: Iterable[dict], k: int = 5) -> dict[str, float]:
    rows = list(rows)
    if not rows:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0, "n": 0}
    return {
        "n": len(rows),
        "recall_at_k": sum(r["recall_at_k"] for r in rows) / len(rows),
        "mrr": sum(r["mrr"] for r in rows) / len(rows),
        "ndcg_at_k": sum(r["ndcg_at_k"] for r in rows) / len(rows),
        "k": k,
    }
