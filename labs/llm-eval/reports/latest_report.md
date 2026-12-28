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
- concise (stub, live=0, stub=40): F1=0.390 faithfulness=0.859 p95=0.7ms
- verbose (stub, live=0, stub=40): F1=0.376 faithfulness=0.819 p95=0.4ms

## Hallucination rate (adversarial)
- live (n=0): unavailable
- stub (n=15): 0.000

## Model comparison

| Provider | Mode | F1 | Faithfulness | p95 ms | $/1k q |
|---|---|---:|---:|---:|---:|
| openai | stub | 0.401 | 0.894 | 0.6 | 0.0225 |
| anthropic | stub | 0.390 | 0.819 | 0.4 | 0.1283 |
| google | stub | 0.401 | 0.894 | 0.6 | 0.0150 |
| qwen | stub | 0.390 | 0.819 | 0.5 | 0.0568 |
| gemma | stub | 0.401 | 0.894 | 0.4 | 0.0000 |
| deepseek | stub | 0.378 | 0.814 | 0.7 | 0.0186 |
| sarvam | stub | 0.390 | 0.859 | 0.7 | 0.0714 |
