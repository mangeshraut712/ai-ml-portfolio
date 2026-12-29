"""Corpus ingest: chunk markdown FAQ into numbered documents."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


def load_corpus(corpus_path: Path) -> list[Document]:
    text = corpus_path.read_text(encoding="utf-8-sig")
    parts = re.split(r"(?m)^# ", text)
    docs: list[Document] = []
    idx = 0
    # Gold IDs refer to headings. Keep the single-document fallback for plain text.
    if len(parts) > 1:
        parts = parts[1:]
    for part in parts:
        part = part.strip()
        if not part:
            continue
        lines = part.splitlines()
        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        docs.append(Document(doc_id=f"doc_{idx}", title=title, text=f"{title}. {body}"))
        idx += 1
    return docs


def load_qa(path: Path, docs: list[Document]) -> list[dict]:
    """Validate answerable questions against this run's corpus before scoring."""
    known = {doc.doc_id for doc in docs}
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}:{number} expected a QA object")
        refs = item.get("relevant_doc_ids")
        if not isinstance(refs, list) or not refs or any(
            not isinstance(ref, str) or ref not in known for ref in refs
        ):
            raise ValueError(
                f"{path.name}:{number} {item.get('id', '?')} requires nonempty "
                "relevant_doc_ids pointing to existing FAQ passages"
            )
        for field in ("id", "question", "answer"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path.name}:{number} requires nonempty text for {field}")
        rows.append(item)
    return rows
