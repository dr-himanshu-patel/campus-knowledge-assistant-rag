# Evaluation Report — Campus Knowledge Assistant

Hand-written QA set: **25 questions** (20 answerable, 5 unanswerable) over 21 indexed chunks from a synthetic campus corpus.

| Metric | Result |
|---|---|
| Context recall@5 | 95.0% |
| Context precision@5 | 48.3% |
| Citation accuracy | 95.0% |
| Refusal accuracy (unanswerable) | 100.0% |
| False refusal rate (answerable) | 0.0% |
| Latency p50 / p95 | 0.27 ms / 0.39 ms |

## Ablation — recall@5 by retrieval mode

| Mode | Recall@5 |
|---|---|
| bm25 | 95.0% |
| vector | 95.0% |
| hybrid | 95.0% |

## Limitations

- Synthetic corpus written for this project; real campus sites are
  larger, messier, and change often. Numbers will drop.
- TF-IDF vectors stand in for neural embeddings; a cross-encoder
  reranker and sentence-transformers are the planned upgrade.
- Extractive answers cannot hallucinate beyond the corpus, but
  they also cannot synthesize across documents like an LLM can.
- QA set is small (25 questions) and written by the same person
  who wrote the corpus, so treat results as a smoke test of the
  pipeline, not a benchmark claim.
