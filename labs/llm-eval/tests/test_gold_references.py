"""Broken answer keys should fail before a generation call or a published score."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ingest import Document, load_qa
import compare_rankings
import run_lab


@pytest.mark.parametrize("refs", [[], "doc_1", ["doc_0", "doc_999"]])
def test_reject_invalid_references_in_both_paths(tmp_path, monkeypatch, refs):
    row = {"id": "q1", "question": "What is Bulbul?", "answer": "TTS", "relevant_doc_ids": refs}
    (tmp_path / "qa.jsonl").write_text(json.dumps(row))
    (tmp_path / "adversarial.jsonl").write_text("")
    monkeypatch.setattr(run_lab, "GOLD_DIR", tmp_path)
    monkeypatch.setattr(compare_rankings, "GOLD_DIR", tmp_path)
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(run_lab, "generate_answer", lambda **kw: pytest.fail("generation attempted"))
    with pytest.raises(ValueError, match="q1.*relevant_doc_ids"):
        run_lab.main()
    with pytest.raises(ValueError, match="q1.*relevant_doc_ids"):
        compare_rankings.compare(3)
    assert not (tmp_path / "latest_report.json").exists()


def test_empty_qa_cannot_produce_a_report(tmp_path, monkeypatch):
    (tmp_path / "qa.jsonl").write_text("  \n")
    (tmp_path / "adversarial.jsonl").write_text("")
    monkeypatch.setattr(run_lab, "GOLD_DIR", tmp_path)
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    with pytest.raises(ValueError, match="qa.jsonl"):
        run_lab.main()


def test_dashboard_explains_missing_reference(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    (tmp_path / "qa.jsonl").write_text('{"id":"missing","relevant_doc_ids":["doc_999"]}')
    monkeypatch.setattr(compare_rankings, "GOLD_DIR", tmp_path)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "ui" / "streamlit_app.py"),
        default_timeout=30,
    ).run()
    assert not app.exception
    assert "missing" in app.error[0].value
    assert "relevant_doc_ids" in app.error[0].value


@pytest.mark.parametrize("field,value", [("answer", None), ("question", "  "), ("id", "")])
def test_invalid_qa_text_is_rejected_before_generation(tmp_path, monkeypatch, field, value):
    row = {"id": "q1", "question": "What is Bulbul?", "answer": "TTS", "relevant_doc_ids": ["doc_1"]}
    row[field] = value
    (tmp_path / "qa.jsonl").write_text(json.dumps(row))
    (tmp_path / "adversarial.jsonl").write_text("")
    monkeypatch.setattr(run_lab, "GOLD_DIR", tmp_path)
    monkeypatch.setattr(run_lab, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(run_lab, "generate_answer", lambda **kw: pytest.fail("generation attempted"))
    with pytest.raises(ValueError, match=f"qa.jsonl:1.*{field}"):
        run_lab.main()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_answer_file_accepts_optional_utf8_bom(tmp_path, encoding):
    path = tmp_path / "qa.jsonl"
    row = {"id": "q1", "question": "Café?", "answer": "Yes", "relevant_doc_ids": ["doc_1"]}
    path.write_text(json.dumps(row, ensure_ascii=False), encoding=encoding)
    assert load_qa(path, [Document("doc_1", "Title", "Text")]) == [row]
