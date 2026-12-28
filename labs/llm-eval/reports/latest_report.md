# LLM Evaluation Lab Report

- Corpus docs: 10
- Gold queries: 40
- Adversarial queries: 15

## Retrieval (TF-IDF)
- Recall@5: 1.000
- MRR: 0.988
- nDCG@5: 0.989

## Rerank (BM25 fusion)
- Recall@3: 1.000
- MRR: 0.975
- nDCG@3: 0.980

Query latency measures retrieval through generation, including reranking and prompt construction. It excludes scoring and simulated stub delays.

## Prompt A/B
- concise: F1=0.341 faithfulness=0.853 p95=0.6ms
- verbose: F1=0.331 faithfulness=0.824 p95=0.6ms

## Hallucination rate (adversarial)
- live (n=0): unavailable
- stub (n=15): 0.000

## Model comparison

| Provider | Mode | F1 | Faithfulness | p95 ms | $/1k q |
|---|---|---:|---:|---:|---:|
| openai | stub | 0.351 | 0.872 | 0.5 | 0.0228 |
| anthropic | stub | 0.345 | 0.818 | 0.6 | 0.1297 |
| google | stub | 0.351 | 0.872 | 0.6 | 0.0152 |
| qwen | stub | 0.345 | 0.818 | 0.6 | 0.0572 |
| gemma | stub | 0.351 | 0.872 | 0.6 | 0.0000 |
| deepseek | stub | 0.337 | 0.825 | 0.6 | 0.0187 |
| sarvam | stub | 0.341 | 0.853 | 0.6 | 0.0718 |
