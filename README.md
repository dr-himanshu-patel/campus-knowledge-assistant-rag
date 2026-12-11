# Campus Knowledge Assistant — Hybrid RAG with Citations

I built this to work through a question I keep coming back to in RAG
systems: how do you make the assistant *trustworthy*, not just fluent?

For a campus help assistant, my answer is two rules:

1. **Every claim carries a citation** like `[library-services]`.
2. **If the documents don't cover it, say so.** A confident wrong answer
   about fees or deadlines is worse than "I don't know."

> **Read first:** [Abstract Overview](docs/ABSTRACT_OVERVIEW.md) ·
> [Technical Guide](docs/TECHNICAL_GUIDE.md) ·
> [Architecture & Diagrams](docs/ARCHITECTURE.md) ·
> [Evaluation Report](reports/evaluation.md) · [Dev Notes](NOTES.md)

## How it works

- Corpus of 12 synthetic campus documents (I wrote them; no scraping,
  no real institution's content), split into 21 chunks
- **Hybrid retrieval:** BM25 keyword search + TF-IDF vector search,
  fused with reciprocal rank fusion, then a lightweight reranker
- **Extractive answers:** the assistant quotes the most relevant
  sentences from retrieved chunks, each with its citation. It cannot
  invent facts beyond the corpus.
- **Refusal threshold:** weak retrieval → honest refusal instead of a
  stitched-together guess

## Results (hand-written QA set, 25 questions)

| Metric | Result |
|---|---|
| Context recall@5 | 95% |
| Context precision@5 | 48% |
| Citation accuracy | 95% |
| Refusal accuracy (unanswerable) | 100% |
| False refusal rate | 0% |
| Latency p50 / p95 | 0.27 ms / 0.39 ms |

Honest caveats: the corpus is small and synthetic, I wrote both the
documents and the questions, and the refusal threshold was tuned on
this same set. Treat the numbers as a pipeline smoke test, not a
benchmark. Details and limitations in the
[evaluation report](reports/evaluation.md).

Interesting finding: on a corpus this small, BM25-only, vector-only,
and hybrid retrieval all reach 95% recall@5. Hybrid earns its keep at
larger scale and with messier wording — the ablation is in the report
so the claim is checkable either way.

## Quick start

No third-party packages required (Python 3.10+).

```bash
PYTHONPATH=src python -m campus_assistant.cli "How long can I book a library study room?"
PYTHONPATH=src python -m campus_assistant.cli --show-retrieval "tuition payment plan"
PYTHONPATH=src python -m campus_assistant.cli "What is the cafeteria menu for Friday?"   # refuses
PYTHONPATH=src python -m campus_assistant.evaluate
PYTHONPATH=src python -m unittest discover tests -v
```

## Repository layout

```
src/campus_assistant/
  corpus.py     Synthetic campus documents (written for this project)
  chunking.py   Sentence-aware chunking with overlap
  retrieval.py  BM25 + TF-IDF hybrid search, RRF fusion, reranker
  assistant.py  Cited extractive answers + refusal logic
  evaluate.py   QA set, metrics, ablation, report writer
  cli.py        Ask questions from the command line
docs/           Abstract overview, technical guide, architecture diagrams
reports/        Generated evaluation report (Markdown + JSON)
tests/          Retrieval, citation, and refusal tests
```

## Notes / TODO

- TF-IDF stands in for neural embeddings and a lexical scorer stands in
  for a cross-encoder reranker. Interfaces are ready for
  sentence-transformers + a real cross-encoder.
- Extractive answers are safe but limited; an LLM generator is the
  next step, keeping the same citation/refusal contract.
- Needs a bigger, real corpus and a held-out QA set written by someone
  else before I trust the numbers.

## License

MIT
