"""run_lab must hand a live model the configured model name and the RAG prompt."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

import generate
import run_lab
from generate import GenerationResult


def _capture_calls(monkeypatch, tmp_path):
    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return GenerationResult(
            provider=kwargs["provider"],
            model=kwargs["model"],
            answer="I don't know",
            prompt_tokens=1,
            completion_tokens=1,
            latency_ms=1.0,
            mode="stub",
        )

    monkeypatch.setattr(run_lab, "generate_answer", fake_generate)
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    assert run_lab.main() == 0
    return calls


def test_sarvam_runs_use_the_configured_model(monkeypatch, tmp_path):
    calls = _capture_calls(monkeypatch, tmp_path)

    sarvam_calls = [c for c in calls if c["provider"] == "sarvam"]
    assert sarvam_calls
    assert {c["model"] for c in sarvam_calls} == {"sarvam-m"}


def test_adversarial_prompts_include_the_retrieved_context(monkeypatch, tmp_path):
    calls = _capture_calls(monkeypatch, tmp_path)

    adversarial = [c for c in calls if c.get("unanswerable")]
    assert adversarial
    for call in adversarial:
        assert call["contexts"]
        assert call["prompt"] != call["question"]
        assert call["contexts"][0] in call["prompt"]


@pytest.mark.parametrize(
    "config",
    [
        "",
        "{}",
        "providers: null",
        "providers: {sarvam: null}",
        "providers: {sarvam: not-a-mapping}",
        "providers: {sarvam: {}}",
        "providers: {sarvam: {default_model: 42}}",
        "providers: {sarvam: {default_model: ' '}}",
    ],
)
def test_sarvam_model_reports_invalid_config(config, monkeypatch, tmp_path):
    configs = shutil.copytree(run_lab.CONFIG_DIR, tmp_path / "configs")
    (configs / "models.yaml").write_text(config, encoding="utf-8")
    monkeypatch.setattr(run_lab, "CONFIG_DIR", configs)
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        run_lab, "generate_answer", lambda **kwargs: pytest.fail("unexpected provider call")
    )

    monkeypatch.setattr(
        run_lab, "load_corpus", lambda path: pytest.fail("unexpected corpus load")
    )
    with pytest.raises(ValueError, match=r"models\.yaml.*providers\.sarvam\.default_model"):
        run_lab.main()


def test_sarvam_trims_the_model_name_before_generation(monkeypatch, tmp_path):
    configs = shutil.copytree(run_lab.CONFIG_DIR, tmp_path / "configs")
    models = configs / "models.yaml"
    config = yaml.safe_load(models.read_text(encoding="utf-8"))
    config["providers"]["sarvam"]["default_model"] = "  custom-model  "
    models.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(run_lab, "CONFIG_DIR", configs)
    calls = _capture_calls(monkeypatch, tmp_path)
    assert {c["model"] for c in calls if c["provider"] == "sarvam"} == {"custom-model"}


def test_comparison_reports_each_provider_mode(monkeypatch, tmp_path, capsys):
    # Simulate one fallback for Google, all live for OpenAI and stubs elsewhere.
    google_calls = 0

    def fake_live(provider, model, prompt):
        nonlocal google_calls
        if provider == "google":
            google_calls += 1
            if google_calls == 1:
                return None
        if provider in {"openai", "google"}:
            return "Example answer", 15, 2
        return None

    monkeypatch.setattr(generate, "live_enabled", lambda: True)
    monkeypatch.setattr(generate, "live_generate", fake_live)
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    assert run_lab.main() == 0

    rows = json.loads((tmp_path / "latest_report.json").read_text())["model_comparison"]
    assert {row["mode"] for row in rows} == {"live", "mixed", "stub"}
    markdown = (tmp_path / "latest_report.md").read_text()
    assert markdown in capsys.readouterr().out
    table = markdown.split("## Model comparison", 1)[1]
    assert "| Provider | Mode |" in table
    for row in rows:
        assert f"| {row['provider']} | {row['mode']} |" in table
