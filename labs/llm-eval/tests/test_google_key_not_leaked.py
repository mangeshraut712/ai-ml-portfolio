from __future__ import annotations

import io
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402


def _google_call(monkeypatch, urlopen):
    monkeypatch.setenv("EVAL_LIVE", "1")
    monkeypatch.setenv("GOOGLE_API_KEY", "SECRETKEY123")
    monkeypatch.setitem(sys.modules, "httpx", None)  # force the urllib path
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return generate.generate_answer(
        provider="google",
        model="gemini-test",
        prompt="p",
        question="What is Sarvam AI?",
        contexts=["Sarvam AI is a company."],
    )


def test_failed_live_google_call_does_not_print_the_api_key(monkeypatch, capsys) -> None:
    def failing_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"quota")
        )

    res = _google_call(monkeypatch, failing_urlopen)

    out = capsys.readouterr()
    assert res.mode == "stub"
    assert "[warn] live google failed" in out.out
    assert "SECRETKEY123" not in out.out + out.err


def test_google_key_travels_in_a_header_not_the_url(monkeypatch) -> None:
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}'

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        return _Resp()

    res = _google_call(monkeypatch, fake_urlopen)

    assert res.mode == "live"
    assert "SECRETKEY123" not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "SECRETKEY123"
