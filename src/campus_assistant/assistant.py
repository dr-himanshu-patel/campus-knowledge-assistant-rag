"""Answering layer: cited answers or an honest refusal.

Two rules I care about more than fluency:
1. Every factual sentence in an answer carries a citation like
   [library-services]. No citation, no claim.
2. If retrieval confidence is low, say "I don't know" instead of
   stitching together a plausible-sounding answer. In a campus help
   setting a wrong confident answer (fees, deadlines) is worse than
   no answer.

Answer generation here is extractive: it selects the most relevant
sentences from the top chunks. That is a deliberate v1 choice — it
cannot hallucinate beyond the corpus, and citation accuracy is exact.
An LLM generator can replace `compose_answer` later; the citation and
refusal contract stays the same.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chunking import chunk_corpus
from .corpus import CORPUS
from .retrieval import HybridRetriever, RetrievedChunk, tokenize

# Below this fused score we treat retrieval as "probably not in corpus".
# Tuned on the evaluation set; see reports/evaluation.md.
REFUSAL_THRESHOLD = 0.035

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str] = field(default_factory=list)  # doc_ids cited
    refused: bool = False
    retrieved: list[RetrievedChunk] = field(default_factory=list)


class CampusAssistant:
    def __init__(self, max_chunk_words: int = 60):
        self.chunks = chunk_corpus(CORPUS, max_chunk_words)
        self.retriever = HybridRetriever(self.chunks)

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievedChunk]:
        candidates = self.retriever.search(question, top_k=top_k * 2)
        return self.retriever.rerank(question, candidates)[:top_k]

    def ask(self, question: str, top_k: int = 5) -> Answer:
        retrieved = self.retrieve(question, top_k)
        if not retrieved or retrieved[0].score < REFUSAL_THRESHOLD:
            return Answer(
                question=question,
                text="I don't have information about that in the campus "
                     "documents I can search. Please check with the "
                     "relevant campus office.",
                refused=True, retrieved=retrieved)
        text, citations = self._compose(question, retrieved)
        return Answer(question, text, citations, refused=False,
                      retrieved=retrieved)

    @staticmethod
    def _compose(question: str,
                 retrieved: list[RetrievedChunk]) -> tuple[str, list[str]]:
        qtokens = set(tokenize(question))
        picked: list[tuple[float, str, str]] = []  # (relevance, sentence, doc_id)
        seen: set[str] = set()
        top_doc = retrieved[0].chunk.doc_id
        for cand in retrieved[:3]:
            for sentence in _SENTENCE.split(cand.chunk.text):
                sentence = sentence.strip()
                if not sentence or sentence in seen:
                    continue
                seen.add(sentence)
                overlap = len(qtokens & set(tokenize(sentence)))
                # Only quote the top document freely. Sentences from other
                # documents need strong overlap, otherwise citations get
                # noisy (measured: citation accuracy was 58% before this).
                if overlap and (cand.chunk.doc_id == top_doc or overlap >= 3):
                    picked.append((overlap, sentence, cand.chunk.doc_id))
        picked.sort(key=lambda x: x[0], reverse=True)
        chosen = picked[:3]
        if not chosen:  # retrieved something but nothing quotable
            top = retrieved[0].chunk
            return (f"{top.text} [{top.doc_id}]", [top.doc_id])
        text = " ".join(f"{s} [{doc}]" for _, s, doc in chosen)
        citations = sorted({doc for _, _, doc in chosen})
        return text, citations
