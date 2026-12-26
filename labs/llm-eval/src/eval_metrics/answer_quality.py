"""Answer overlap helpers for prompt evaluation."""

from __future__ import annotations

from .lexical import tokens


def token_f1(pred: str, gold: str) -> float:
    if pred is None or gold is None:
        raise TypeError("pred and gold must be strings, not None")
    p = tokens(pred)
    g = tokens(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = 0
    bag = list(g)
    for t in p:
        if t in bag:
            bag.remove(t)
            common += 1
    precision = common / len(p)
    recall = common / len(g)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
