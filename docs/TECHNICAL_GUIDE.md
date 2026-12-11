# Technical Guide — Campus Knowledge Assistant

*Engineering deep-dive. Start with [ABSTRACT_OVERVIEW.md](ABSTRACT_OVERVIEW.md)
and [ARCHITECTURE.md](ARCHITECTURE.md) if you want the short version.*

## 1. What I was trying to learn

Most RAG demos stop at "embed documents, retrieve, prompt an LLM."
The parts that decide whether such a system is usable in production
are the unglamorous ones: chunking, hybrid retrieval, reranking,
citation enforcement, refusal behaviour, and evaluation. I built those
parts properly, with simple stand-ins where a model would normally sit,
so each piece can be measured and swapped independently.

## 2. Corpus and chunking

12 synthetic campus documents (`corpus.py`), written for this project.
I deliberately did not scrape a real college site: licensing aside,
a corpus I wrote has known ground truth, which makes evaluation exact.

Chunking (`chunking.py`) is sentence-aware: pack sentences up to ~60
words, carry one sentence of overlap into the next chunk. That gives
21 chunks. Chunk size is a trade-off — smaller chunks retrieve more
precisely, larger chunks carry more answer context. `max_words` is a
constructor parameter so the evaluation can sweep it later.

## 3. Hybrid retrieval

Two rankers over the same chunks (`retrieval.py`):

- **BM25** (k1=1.5, b=0.75) over title+text tokens, stopwords removed.
  Exact-term strength: "IELTS", "bursary", "co-op".
- **TF-IDF cosine** as the vector side. Honest stand-in for neural
  embeddings; same interface a sentence-transformers embedder exposes.

Rankings are merged with **reciprocal rank fusion** (RRF, k=60):
`score = Σ 1/(60 + rank)`. RRF needs no score normalization between
rankers, which is why I prefer it over weighted score blending here.

A lightweight **reranker** then adjusts the top candidates by query-term
coverage and title match. It fixes a failure I saw in testing: fusion
promoting a chunk that repeats one query term over a chunk covering
all terms once. A cross-encoder would do this job better; the
interface (`rerank(query, candidates)`) is where it would plug in.

### Ablation result worth noting

On this corpus, BM25-only, vector-only, and hybrid all hit 95%
recall@5. With 21 chunks and questions written in similar words to the
documents, there is little paraphrase gap for hybrid search to close.
I kept the ablation in the evaluation so this is visible rather than
assumed. Hybrid should pull ahead with a larger corpus and questions
written by people who have not seen the documents.

## 4. Answering: citations and refusal

`assistant.py` enforces two rules:

1. **Extractive, cited answers.** The answer quotes up to three
   sentences from retrieved chunks, each followed by `[doc-id]`.
   Sentences from the top document are quoted freely; sentences from
   other documents need strong query overlap (≥3 shared terms). That
   restriction came from measurement: citation accuracy was 58%
   before it, 95% after, because the composer was quoting loosely
   related chunks.
2. **Refusal threshold.** If the top fused score is below 0.035, the
   assistant refuses. The threshold was tuned on the evaluation set
   (answerable minimum ≈ 0.0353, unanswerable maximum ≈ 0.0348) —
   which means it is fitted to this set and needs a held-out set
   before anyone trusts it. Noted in NOTES.md as well.

Extractive answering cannot hallucinate beyond the corpus, but it also
cannot synthesize across documents or rephrase for clarity. An LLM
generator is the planned v3; the citation/refusal contract is designed
to survive that change, with citation verification against retrieved
chunks as the enforcement mechanism.

## 5. Evaluation

25 hand-written questions: 20 answerable with gold document labels,
5 unanswerable. Metrics (`evaluate.py`):

| Metric | Result | Reading |
|---|---|---|
| Context recall@5 | 95% | gold doc in top-5 for 19/20 questions |
| Context precision@5 | 48% | top-5 contains non-gold chunks; with ~2 chunks/doc this ceiling is structural |
| Citation accuracy | 95% | cited docs are gold docs |
| Refusal accuracy | 100% | all 5 unanswerable refused |
| False refusal rate | 0% | no answerable question refused |
| Latency p50/p95 | 0.27/0.39 ms | tiny corpus, in-memory index |

The one recall miss: "What happens if I cheat on an exam?" retrieves
library-services first (exam-period study floors) — a nice example of
lexical overlap misleading retrieval, and exactly what a cross-encoder
reranker should fix.

## 6. Running it

```bash
PYTHONPATH=src python -m campus_assistant.cli "How long can I book a library study room?"
PYTHONPATH=src python -m campus_assistant.cli --show-retrieval "tuition payment plan"
PYTHONPATH=src python -m campus_assistant.evaluate
PYTHONPATH=src python -m unittest discover tests -v
```

Standard library only, Python 3.10+.

## 7. Limitations and next steps

- Synthetic corpus, self-written QA set, threshold tuned on the test
  set. Biggest need: real corpus + held-out questions from other people.
- TF-IDF ≠ semantic embeddings; paraphrase-heavy questions will suffer.
- No conversation memory, no follow-up questions, no UI yet.
- Next: sentence-transformers embeddings, cross-encoder reranker,
  chunk-size sweep, LLM generator with citation verification, then a
  small web UI.
