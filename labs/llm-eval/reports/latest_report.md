# LLM Evaluation Lab Report

- Corpus docs: 10
- Gold queries: 40
- Adversarial queries: 15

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
