"""A stub abstention must not improve the reported live answer rate."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_lab
from generate import GenerationResult


@pytest.mark.parametrize("live_limit", [0, 1, 1000])
def test_report_separates_adversarial_modes(tmp_path, monkeypatch, live_limit):
    live = 0

    def fake(**kwargs):
        nonlocal live
        use_live = kwargs.get("unanswerable") and live < live_limit
        if use_live:
            live += 1
        return GenerationResult(kwargs["provider"], kwargs["model"],
                                "invented" if use_live else "unknown",
                                1, 1, 0, "live" if use_live else "stub")

    monkeypatch.setattr(run_lab, "generate_answer", fake)
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    assert run_lab.main() == 0
    report = json.loads((tmp_path / "latest_report.json").read_text())
    total = report["adversarial_n"]
    assert total > 1
    assert report["hallucination_rate_adversarial"] == live / total
    assert report["adversarial_by_mode"] == {
        "live": {"n": live, "rate": 1.0 if live else None},
        "stub": {"n": total - live, "rate": 0.0 if total > live else None},
    }
    text = (tmp_path / "latest_report.md").read_text()
    assert f"live (n={live}): " + ("1.000" if live else "unavailable") in text
    assert f"stub (n={total-live}): " + ("0.000" if total > live else "unavailable") in text
