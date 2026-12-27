"""live_generate routing and response parsing, with the HTTP call faked."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402

OPENAI_REPLY = {
    "choices": [{"message": {"content": " Paris. "}}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 2},
}


@pytest.fixture
def calls(monkeypatch):
    seen = []
    replies = {}

    def fake_http_json(url, payload, headers, timeout=60.0):
        seen.append({"url": url, "payload": payload, "headers": headers})
        for prefix, reply in replies.items():
            if url.startswith(prefix):
                return reply
        return OPENAI_REPLY

    monkeypatch.setattr(generate, "_http_json", fake_http_json)
    for name in set(generate.PROVIDER_ENV.values()):
        monkeypatch.setenv(name, "test-key")
    for name in ("SARVAM_BASE_URL", "DEEPSEEK_BASE_URL", "QWEN_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    return seen, replies


@pytest.mark.parametrize(
    ("provider", "url"),
    [
        ("openai", "https://api.openai.com/v1/chat/completions"),
        ("sarvam", "https://api.sarvam.ai/v1/chat/completions"),
        ("deepseek", "https://api.deepseek.com/v1/chat/completions"),
        ("qwen", "https://api.openai.com/v1/chat/completions"),
    ],
)
def test_openai_compatible_providers_hit_their_endpoint(calls, provider, url):
    seen, _ = calls
    assert generate.live_generate(provider, "m-1", "Q?") == ("Paris.", 11, 2)
    assert seen[0]["url"] == url
    assert seen[0]["headers"]["Authorization"] == "Bearer test-key"
    assert seen[0]["payload"]["model"] == "m-1"
    assert seen[0]["payload"]["messages"][-1] == {"role": "user", "content": "Q?"}


def test_base_url_overrides_are_respected(calls, monkeypatch):
    seen, _ = calls
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://proxy.example/v1/")
    generate.live_generate("deepseek", "m", "Q?")
    assert seen[0]["url"] == "https://proxy.example/v1/chat/completions"


def test_anthropic_joins_text_blocks_and_reads_usage(calls):
    seen, replies = calls
    replies["https://api.anthropic.com"] = {
        "content": [
            {"type": "text", "text": "Hello "},
            {"type": "tool_use", "name": "x"},
            {"type": "text", "text": "world"},
        ],
        "usage": {"input_tokens": 7, "output_tokens": 3},
    }
    assert generate.live_generate("anthropic", "claude-x", "Q?") == ("Hello world", 7, 3)
    assert seen[0]["headers"]["x-api-key"] == "test-key"
    assert seen[0]["payload"]["messages"] == [{"role": "user", "content": "Q?"}]


def test_anthropic_empty_reply_abstains_like_other_providers(calls):
    _, replies = calls
    replies["https://api.anthropic.com"] = {"content": [], "usage": {}}
    answer, prompt_tokens, completion_tokens = generate.live_generate("anthropic", "c", "a b c")
    assert answer == "I don't know"
    assert prompt_tokens == 3
    assert completion_tokens >= 1


@pytest.mark.parametrize("provider", ["google", "gemma"])
def test_google_family_uses_generate_content_with_header_key(calls, provider):
    seen, replies = calls
    replies["https://generativelanguage.googleapis.com"] = {
        "candidates": [{"content": {"parts": [{"text": "Yes"}, {"text": " indeed"}]}}]
    }
    answer, _, _ = generate.live_generate(provider, "gemini-x", "Q?")
    assert answer == "Yes indeed"
    assert seen[0]["url"].endswith("/models/gemini-x:generateContent")
    assert "test-key" not in seen[0]["url"]
    assert seen[0]["headers"]["x-goog-api-key"] == "test-key"


def test_missing_key_or_unknown_provider_falls_back(calls, monkeypatch):
    seen, _ = calls
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert generate.live_generate("anthropic", "c", "Q?") is None
    assert generate.live_generate("mystery", "m", "Q?") is None
    assert seen == []


def test_live_failure_falls_back_to_the_stub(monkeypatch, capsys):
    monkeypatch.setenv("EVAL_LIVE", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def boom(*args, **kwargs):
        raise RuntimeError("HTTP 500 from https://api.openai.com")

    monkeypatch.setattr(generate, "_http_json", boom)
    result = generate.generate_answer(
        "openai", "m", "prompt", "What is Saaras?", ["Saaras is speech-to-text."]
    )
    assert result.mode == "stub"
    assert result.answer.startswith("Saaras is Sarvam's speech-to-text")
    assert "live openai failed" in capsys.readouterr().out


@pytest.mark.parametrize("provider", ["google", "gemma"])
@pytest.mark.parametrize("usage, expected", [
    ({"promptTokenCount": 71, "candidatesTokenCount": 13}, (71, 13)),
    ({"promptTokenCount": 0}, (0, 2)),
    ({"candidatesTokenCount": 0}, (3, 0)),
    ({"promptTokenCount": -1, "candidatesTokenCount": 7}, (3, 7)),
    ({"promptTokenCount": 5, "candidatesTokenCount": True}, (5, 2)),
    ({"promptTokenCount": "unknown", "candidatesTokenCount": 1.5}, (3, 2)),
    (None, (3, 2)),
    ([], (3, 2)),
])
def test_google_usage_counts_override_estimates_independently(calls, provider, usage, expected):
    _, replies = calls
    replies["https://generativelanguage.googleapis.com"] = {
        "candidates": [{"content": {"parts": [{"text": "Yes indeed"}]}}],
        "usageMetadata": usage,
    }
    result = generate.live_generate(provider, "fixture", "Is it true?")
    assert result == ("Yes indeed", *expected)
