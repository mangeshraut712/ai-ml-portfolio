"""Minimal Streamlit dashboard for LLM Evaluation Lab reports."""

from __future__ import annotations

import json
import sys
from statistics import mean
from pathlib import Path

import streamlit as st

src = str(Path(__file__).resolve().parents[1] / "src")
if src not in sys.path:
    sys.path.insert(0, src)
from compare_rankings import compare

REPORT = Path(__file__).resolve().parents[1] / "reports" / "latest_report.json"

st.set_page_config(page_title="LLM Evaluation Lab", layout="wide")
st.title("LLM Evaluation Lab")
st.caption("Retrieval · faithfulness · latency/cost · model comparison")

if not REPORT.exists():
    st.warning("No report yet. Run: `make lab-llm-eval`")
    st.stop()

report = json.loads(REPORT.read_text())
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Recall@{report['retrieval']['k']}", f"{report['retrieval']['recall_at_k']:.3f}")
c2.metric(f"MRR@{report['retrieval']['k']}", f"{report['retrieval']['mrr']:.3f}")
c3.metric(f"Rerank MRR@{report['rerank']['k']}", f"{report['rerank']['mrr']:.3f}")
by_mode = report.get("adversarial_by_mode")
if by_mode:
    for mode, stats in by_mode.items():
        rate = f"{stats['rate']:.3f}" if stats["n"] else "unavailable"
        c4.metric(f"Hallucination rate · {mode} (n={stats['n']})", rate)
else:
    c4.metric("Hallucination rate (mode unknown)", f"{report['hallucination_rate_adversarial']:.3f}")

st.subheader("Does reranking help?")
st.caption("Offline comparison on the checked-in FAQ questions. Both methods start with the same five TF-IDF candidates.")
k = st.slider("Results scored per question", 1, 5, 3)
try:
    rows = compare(k)
except ValueError as exc:
    st.error(f"Cannot compare rankings. {exc}")
    st.stop()
if rows:
    for column, metric in zip(st.columns(3), ("Recall", "MRR", "nDCG")):
        baseline = mean(row["baseline"][metric] for row in rows)
        fusion = mean(row["reranked"][metric] for row in rows)
        difference = round(fusion - baseline, 3)
        delta = f"{difference:+.3f} vs TF-IDF" if difference else None
        column.metric(f"Fusion {metric}@{k}", f"{fusion:.3f}", delta)
        column.caption(f"TF-IDF {baseline:.3f}")

    changed_only = st.checkbox("Show only questions with a score change", value=True)
    details = [{
        "Question": row["question"], "Relevant IDs": ", ".join(row["relevant"]),
        "TF-IDF": ", ".join(row["TF-IDF"]), "Fusion": ", ".join(row["Fusion"]),
        "Δ nDCG": round(row["reranked"]["nDCG"] - row["baseline"]["nDCG"], 4),
    } for row in rows if not changed_only or row["baseline"] != row["reranked"]]
    st.caption(f"Showing {len(details)} of {len(rows)} questions. Positive changes favor fusion.")
    if details:
        st.dataframe(details, hide_index=True)
else:
    st.warning("No questions available for comparison.")

st.subheader("Prompt A/B")
st.json(report["prompt_ab"])

st.subheader("Model comparison")
st.dataframe(report["model_comparison"])
