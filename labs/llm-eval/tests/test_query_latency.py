"""Use a deterministic clock to distinguish query latency from scoring and stub bias."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_lab
from generate import GenerationResult


def test_report_times_retrieval_through_generation(monkeypatch, tmp_path):
    now = 0.0

    def timed(fn, seconds):
        def call(*args, **kwargs):
            nonlocal now
            now += seconds
            return fn(*args, **kwargs)
        return call

    def stub(**kwargs):
        return GenerationResult(kwargs["provider"], kwargs["model"], "answer", 1, 1, 999, "stub")

    monkeypatch.setattr(run_lab, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    for cls, method, duration in [
        (run_lab.TfidfRetriever, "search", 0.002),
        (run_lab.BM25Reranker, "rerank", 0.003),
    ]:
        monkeypatch.setattr(cls, method, timed(getattr(cls, method), duration))
    monkeypatch.setattr(run_lab, "generate_answer", timed(stub, 0.005))
    monkeypatch.setattr(run_lab, "token_f1", timed(run_lab.token_f1, 0.1))
    assert run_lab.main() == 0
    report = json.loads((tmp_path / "latest_report.json").read_text())
    assert report["prompt_ab"] and report["model_comparison"]
    for row in report["prompt_ab"].values():
        assert row["p95_latency_ms"] == pytest.approx(10)
    for row in report["model_comparison"]:
        assert row["p50_latency_ms"] == row["p95_latency_ms"] == 10
        assert row["batch_wall_ms"] == pytest.approx(110 * report["gold_n"])
