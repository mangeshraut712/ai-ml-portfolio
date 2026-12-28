# LLM Evaluation Lab

Interview-grade **benchmarking / experimentation / evaluation** harness inside the Sarvam AI Cookbook.

Closes the portfolio gap the VAD challenge does not cover: RAG retrieval quality,
faithfulness, hallucination traps, latency/cost, prompt A/B, and multi-model comparison.

## FAQ index settings

The baseline uses TF-IDF and assigns one document ID per Markdown FAQ section.
The gold answers reference those IDs, so changing chunk boundaries would invalidate
the comparison. Remove `chunk_size` and `chunk_overlap` from older copies of
`configs/experiments/baseline_rag.yaml`. Keep `embedder` set to `tfidf`.
Set both depths to positive integers. Retrieval depth (`top_k`) cannot exceed
the number of FAQ sections. Reranking depth (`rerank_k`) cannot exceed `top_k`.

## Why this lives here

Yes — this cookbook is a valid home. Keep product demos under `examples/` and put
systematic evaluation under `labs/llm-eval/` so recruiters can find both:

| Path | Story |
|---|---|
| `examples/` | Ship India-first apps |
| `labs/llm-eval/` | Measure models like a research / applied-AI engineer |
| `examples/sarvam-vad-challenge/` | Speech ML under interview constraints |

Classical ML fundamentals live in this monorepo under [`mlfs/`](../../mlfs/).
Sarvam product demos: [`sarvam-ai-cookbook`](https://github.com/mangeshraut712/sarvam-ai-cookbook).

## One-command demo (offline, no API keys)

```bash
# from repo root
.venv/bin/pip install -q scikit-learn rank-bm25 pyyaml
make lab-llm-eval
```

This runs:

1. Ingest FAQ corpus → TF-IDF (+ optional dense) index  
2. Retrieval metrics: Recall@k, MRR, nDCG  
3. Rerank fusion  
4. Faithfulness / hallucination heuristics on gold + adversarial sets  
5. Prompt A/B  
6. Latency + cost estimate table  
7. Model comparison leaderboard (configured providers; offline stubs if no keys)

## Layout

```text
labs/llm-eval/
├── configs/models.yaml pricing.yaml experiments/
├── data/corpus/  data/gold/qa.jsonl  data/gold/adversarial.jsonl
├── src/          ingest retrieve rerank generate compare report + metrics/
├── tests/
├── notebooks/llm_eval_walkthrough.ipynb
├── ui/streamlit_app.py
└── reports/      # generated JSON/MD
```

## Metrics glossary (say these in interviews)

| Metric | Measures |
|---|---|
| Recall@k | Mean fraction of each question’s distinct relevant documents found in the first k results |
| MRR | Mean reciprocal rank of first relevant hit |
| nDCG@k | Rank-discounted gain relative to the ideal ranking. This benchmark uses binary relevance. |
| Faithfulness | Answer claims supported by retrieved context |
| Hallucination rate | Non-abstentions on adversarial queries by live or stub mode. Missing groups have no rate. |
| p50/p95 latency | Measured retrieval, reranking, prompt assembly and generation. Excludes scoring and simulated stub delays. |
| $/1k queries | Token pricing × usage |

## Reading prompt A/B scores

Each prompt reports its own live and stub sample counts. The scores include
all answers for that prompt. If either prompt is mixed, different fallback
rates can explain a score difference. Compare the counts before attributing
a difference to the wording of a prompt.

## Model comparison matrix

The Mode column shows how each provider's answers were generated. A `live`
row used provider responses throughout, a `stub` row used local answers
throughout, and a `mixed` row includes both. Only `live` rows represent
provider performance without stub results.

Configured in `configs/models.yaml`:

OpenAI · Claude · Gemini · Qwen · Gemma · DeepSeek · Sarvam

Runs offline with deterministic stub generators when `API` keys are absent so CI
and local demos always work. Plug real keys via env vars to swap stubs for live calls.


## Offline vs live providers

| Mode | How | When |
|---|---|---|
| **Stub (default)** | Leave `EVAL_LIVE` unset | CI, local demos, `make lab-llm-eval` |
| **Live** | `EVAL_LIVE=1` + API keys | Optional A/B against real models |

```bash
# Offline (CI-safe)
make lab-llm-eval

# Live (optional; skips providers whose keys are missing)
export EVAL_LIVE=1
export OPENAI_API_KEY=...          # optional
export ANTHROPIC_API_KEY=...       # optional
export GOOGLE_API_KEY=...          # optional
export SARVAM_API_KEY=...          # optional
make lab-llm-eval-live
```

Live calls use lightweight HTTP (`urllib`; optional `httpx` if installed). Provider
failures fall back to stubs so the lab stays runnable. CI must **not** set
`EVAL_LIVE`.

Gold size and labeling: [`DATA_CARD.md`](./DATA_CARD.md) (40 QA + 15 adversarial).


Token F1 and lexical support use the same case-folded Unicode words. Combining
marks stay attached to their letters, so Hindi vowel signs affect the score.
Token F1 counts repeated words. Lexical support counts distinct content words.
Scripts without spaces are compared as contiguous runs, without dictionary
segmentation.

The offline abstention heuristic recognizes complete `I don't know`,
`I do not know`, `unknown` and `n/a` responses, allowing punctuation, quotes,
Markdown wrappers and typographic apostrophes. An abstention prefix followed by
another claim is scored as answer text rather than receiving an automatic
faithfulness score of 1. This finite phrase heuristic is not a semantic detector
of arbitrary refusals or hallucinations.

### Compare retrieval at equal cutoffs

From the repository root run `.venv/bin/python -m streamlit run labs/llm-eval/ui/streamlit_app.py`.
Choose one to five results per question. The comparison recomputes the rankings
from local FAQ data, independently of the saved report. Both methods use the
same five candidates and the same cutoff for recall, reciprocal rank and nDCG.
Clear the filter to inspect every question. No model requests are made.

For example, suppose a question needs documents A and B and its first two
results are A and C. Recall@2 is 1/2 because B is missing. A hit-rate
metric would give full credit for finding A. If another question needs
only D and retrieves it, mean Recall@2 across the two questions is
(0.5 + 1) / 2 = 0.75. Each question has equal weight.

A repeated result occupies a ranking slot but earns no extra credit.
A question with no relevant IDs receives zero recall in this implementation.
