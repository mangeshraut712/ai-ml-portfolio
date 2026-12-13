"""_live_openai_compatible must survive null content and empty choices."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

import generate


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": "   "}}]},
        {"choices": [{"message": {}}]},
        {"choices": []},
        {},
    ],
)
def test_empty_completion_becomes_i_dont_know(monkeypatch, payload):
    monkeypatch.setattr(generate, "_http_json", lambda *a, **k: payload)

    answer, prompt_tokens, completion_tokens = generate._live_openai_compatible(
        "key", "model", "question"
    )

    assert answer == "I don't know"
    assert prompt_tokens > 0
    assert completion_tokens == generate._estimate_tokens(answer)


def test_reported_zero_usage_is_preserved(monkeypatch):
    payload = {"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    monkeypatch.setattr(generate, "_http_json", lambda *a, **k: payload)

    assert generate._live_openai_compatible("key", "model", "q") == ("I don't know", 0, 0)


def test_normal_completion_is_stripped(monkeypatch):
    payload = {
        "choices": [{"message": {"content": " Paris \n"}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2},
    }
    monkeypatch.setattr(generate, "_http_json", lambda *a, **k: payload)

    assert generate._live_openai_compatible("key", "model", "q") == ("Paris", 7, 2)
