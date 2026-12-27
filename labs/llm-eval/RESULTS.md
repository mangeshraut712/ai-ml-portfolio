# LLM Eval Results

**Date:** 2026-12-27

**Mode:** **STUB** (CI-safe) — this rerun explicitly used `EVAL_LIVE=0`.

**CI:** always runs stub (`EVAL_LIVE` unset). Live path is optional and local-only.

Gold: 40 QA + 15 adversarial · corpus: 10 FAQ docs — see [`DATA_CARD.md`](DATA_CARD.md).

## How to reproduce

```bash
# Stub baseline (CI-equivalent)
make lab-llm-eval

# Optional live providers (requires keys; not used in CI)
EVAL_LIVE=1 make lab-llm-eval-live
```

Artifacts: `reports/latest_report.json`, `reports/latest_report.md`.

## Offline measurements

These timings depend on local hardware and load. Earlier reports used simulated
provider delays, so their latency numbers are not comparable. The live group has
no observations in this run.

## Retrieval (TF-IDF)
- Recall@5: 1.000
- MRR: 0.981
- nDCG@5: 0.986

## Rerank (BM25 fusion)
- Recall@3: 0.975
- MRR: 0.963
- nDCG@3: 0.964

Query latency measures retrieval through generation, including reranking and prompt construction. It excludes scoring and simulated stub delays.

## Prompt A/B
- concise: F1=0.341 faithfulness=0.850 p95=1.0ms
- verbose: F1=0.331 faithfulness=0.824 p95=1.2ms

## Hallucination rate (adversarial)
- live (n=0): unavailable
- stub (n=15): 0.000

## Model comparison

| Provider | Mode | F1 | Faithfulness | p95 ms | $/1k q |
|---|---|---:|---:|---:|---:|
| openai | stub | 0.351 | 0.861 | 1.0 | 0.0213 |
| anthropic | stub | 0.345 | 0.817 | 1.4 | 0.1217 |
| google | stub | 0.351 | 0.861 | 0.6 | 0.0142 |
| qwen | stub | 0.345 | 0.817 | 0.6 | 0.0531 |
| gemma | stub | 0.351 | 0.861 | 1.9 | 0.0000 |
| deepseek | stub | 0.337 | 0.793 | 1.1 | 0.0172 |
| sarvam | stub | 0.341 | 0.850 | 1.0 | 0.0665 |

## Live eval

Not run on 2026-12-27 — verification used offline stubs. To capture live metrics:

```bash
EVAL_LIVE=1 OPENAI_API_KEY=… make lab-llm-eval-live
# then refresh this file from reports/latest_report.md (mode=live / mixed)
```

Missing keys fall back to stub so the harness does not crash; CI must never set `EVAL_LIVE`.

## Abstention regression check

The complete-phrase abstention fix passed the offline verification above.
All existing rounded quality and cost values in these tables were reproduced;
the generated JSON report was refreshed. Unsupported claims following an
abstention prefix no longer receive the abstention exemption. These remain
heuristic scores and provider-flavored stubs, with no live-model comparison claim.
