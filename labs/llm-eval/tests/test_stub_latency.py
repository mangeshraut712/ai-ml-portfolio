"""A secondary speech passage should not determine the question topic."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compare_rankings import compare
from generate import stub_answer
from ingest import load_corpus
from paths import CORPUS_DIR


@pytest.fixture(scope="module")
def benchmark():
    docs = {d.doc_id: d.text for d in load_corpus(CORPUS_DIR / "indic_ai_faq.md")}
    return {r["id"]: (r["question"], [docs[k] for k in r["Fusion"]]) for r in compare(3)}


@pytest.mark.parametrize("key,topic", [
    ("q4", "per language"), ("q15", "ndcg"), ("q19", "cosine"), ("q37", "p50"),
])
def test_secondary_passage_does_not_change_topic(benchmark, key, topic):
    question, passages = benchmark[key]
    speech = benchmark["q3"][1]
    distractor = next(p for p in speech if "800ms" in p)
    other = [p for p in passages if p != distractor]
    answer = stub_answer("sarvam", question, other)
    assert topic in answer.lower()
    assert stub_answer("sarvam", question, passages) == answer
    assert stub_answer("sarvam", question, other + [distractor]) == answer


@pytest.mark.parametrize("key", ["q3", "q13"])
def test_speech_latency_target(benchmark, key):
    question, passages = benchmark[key]
    assert "800ms" in stub_answer("sarvam", question, passages)


def test_speech_target_requires_evidence():
    answer = stub_answer("sarvam", "What is the STT latency?", ["No target is specified."])
    assert "800ms" not in answer


def test_speech_latency_matches_a_complete_measurement():
    question = "What is the STT latency?"
    assert "under 800ms" not in stub_answer("sarvam", question, ["Speech budget is 1800ms."])
    assert "under 800ms" in stub_answer("sarvam", question, ["Speech budget under 800 ms."])
