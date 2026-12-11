# Abstract Overview — Campus Knowledge Assistant

*For hiring managers and non-specialist readers. Technical detail:
[TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md). Diagrams:
[ARCHITECTURE.md](ARCHITECTURE.md).*

## The problem

Students ask the same questions all term: admission requirements, fees,
library hours, exam rules, where to get help. The answers exist in
campus documents, but they are scattered, and a chatbot that guesses
wrong about a deadline or a fee creates real harm. The hard part of a
knowledge assistant is not generating fluent text — it is knowing
*where the answer came from* and *when to stay silent*.

## What I built

A question-answering assistant over a small set of campus documents
(synthetic ones I wrote for this project, so nothing is scraped or
copied from a real institution). For each question it:

1. **Searches two ways at once** — keyword search for exact terms
   (IELTS, co-op, bursary) and vector search for paraphrased questions —
   then merges and reranks the results. This is the "hybrid retrieval"
   pattern used in production RAG systems.
2. **Answers only from retrieved text**, quoting the relevant sentences
   and attaching a citation to each one, like `[tuition-and-fees]`.
3. **Refuses when the documents don't cover the question** — for
   example, cafeteria menus or parking prices, which are not in the
   corpus — instead of inventing an answer.

## Why these choices

- **Citations make answers checkable.** A student (or an auditor) can
  open the cited document and verify the claim in seconds.
- **Refusal is a feature.** In testing, the assistant correctly refused
  all unanswerable questions and wrongly refused none of the answerable
  ones.
- **Measured, not demoed.** A hand-written set of 25 questions with
  known correct documents measures retrieval quality, citation
  accuracy, refusal behaviour, and latency. An ablation compares
  keyword-only, vector-only, and hybrid search — on this small corpus
  they tie, and the report says so plainly.

## Results

Context recall@5 **95%**, citation accuracy **95%**, refusal accuracy
**100%**, false refusals **0%**, answers in under a millisecond.
Caveats, stated in the report: small synthetic corpus, questions
written by the same person who wrote the documents. This validates the
pipeline design; it is not a claim about performance on a real campus
website.

## About the author

I'm Himanshu Patel — PhD in computer vision/ML, instructor in AI &
Data Analytics at Saskatchewan Polytechnic. This is the second in a
small series of portfolio projects where I focus on the engineering
around AI models: evaluation, guardrails, and honest limitations.
