# Dev notes

## 2026-12-10
- Wrote the corpus myself instead of scraping a college site. Synthetic
  but with known ground truth, which makes evaluation honest.
- First evaluation run: recall@5 95%, but citation accuracy only 58%
  and refusal accuracy 60%. Two fixes came out of looking at failures:
  1. Composer now only quotes non-top documents with strong term
     overlap. Citation accuracy 58% -> 95%.
  2. Refusal threshold raised 0.012 -> 0.035 after checking score
     distributions. Refusal accuracy 60% -> 100%, false refusals 0%.
     Warning to self: threshold is tuned ON the eval set. Needs a
     held-out set before trusting it.
- Ablation surprise: BM25 = vector = hybrid at 95% recall. Corpus is
  too small/clean for hybrid to matter. Keep measuring as corpus grows.
- Known miss: "What happens if I cheat on an exam?" ranks library
  (exam study floors) above academic integrity. Cross-encoder reranker
  is the likely fix.
- TODO: sentence-transformers, cross-encoder, real corpus, held-out QA
  written by someone else, LLM generator with citation verification, UI.
