"""A fallback in one prompt arm must be visible even if other calls succeed."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_lab
from generate import GenerationResult


@pytest.mark.parametrize("first_mode", ["live", "stub"])
def test_prompt_modes_are_independent(tmp_path, monkeypatch, first_mode):
    seen = False

    def fake(**kwargs):
        nonlocal seen
        mode = "live"
        if kwargs.get("style") == "concise":
            mode = first_mode if not seen else "stub"
            seen = True
        return GenerationResult(kwargs["provider"], kwargs["model"], "unknown", 1, 1, 0, mode)

    monkeypatch.setattr(run_lab, "generate_answer", fake)
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    assert run_lab.main() == 0
    report = json.loads((tmp_path / "latest_report.json").read_text())
    markdown = (tmp_path / "latest_report.md").read_text()
    total = report["gold_n"]
    live = int(first_mode == "live")
    for arm, count, mode in [
        ("concise", live, "mixed" if live else "stub"),
        ("verbose", total, "live"),
    ]:
        block = report["prompt_ab"][arm]
        assert block["mode_counts"] == {"live": count, "stub": total - count}
        assert block["mode"] == mode
        assert f"{arm} ({mode}, live={count}, stub={total - count})" in markdown
