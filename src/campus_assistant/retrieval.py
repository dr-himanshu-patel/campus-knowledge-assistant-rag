"""Hybrid retrieval: BM25 + TF-IDF vectors, fused, then reranked.

Why hybrid? Keyword search (BM25) is exact but brittle to wording;
vector search handles paraphrase but can drift. In practice the
combination beats either alone, which the evaluation here checks.

Honesty note: the "vector" side is TF-IDF cosine, not a neural
embedding model. It keeps the repo dependency-free and reproducible.
The interface is the same one a sentence-transformers embedder would
use, so swapping it in later is a small change. Same for the reranker:
a lightweight lexical cross-scorer stands in for a cross-encoder.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "is",
    "are", "can", "i", "do", "does", "what", "how", "when", "where",
    "with", "my", "me", "it", "this", "that", "be", "by", "at", "from",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tokens = [tokenize(c.title + " " + c.text) for c in chunks]
        self._tf = [Counter(t) for t in self._tokens]
        self._doc_len = [len(t) for t in self._tokens]
        self._avg_len = sum(self._doc_len) / max(len(chunks), 1)
        df: Counter = Counter()
        for tokens in self._tokens:
            df.update(set(tokens))
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
                     for t, c in df.items()}
        # TF-IDF vectors, L2-normalized for cosine similarity.
        self._vectors = []
        for tf in self._tf:
            vec = {t: (1 + math.log(c)) * self._idf.get(t, 0.0)
                   for t, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._vectors.append({t: v / norm for t, v in vec.items()})

    # -- individual rankers ---------------------------------------------
    def _bm25_scores(self, query_tokens: list[str]) -> list[float]:
        k1, b = 1.5, 0.75
        scores = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            for t in query_tokens:
                if t not in tf:
                    continue
                idf = self._idf.get(t, 0.0)
                denom = tf[t] + k1 * (1 - b + b * self._doc_len[i] / self._avg_len)
                score += idf * tf[t] * (k1 + 1) / denom
            scores.append(score)
        return scores

    def _vector_scores(self, query_tokens: list[str]) -> list[float]:
        qtf = Counter(query_tokens)
        qvec = {t: (1 + math.log(c)) * self._idf.get(t, 0.0)
                for t, c in qtf.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        return [sum(qvec.get(t, 0.0) * v for t, v in vec.items())
                for vec in self._vectors]

    @staticmethod
    def _ranks(scores: list[float]) -> dict[int, int]:
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return {idx: rank + 1 for rank, idx in enumerate(order) if scores[idx] > 0}

    # -- public API -------------------------------------------------------
    def search(self, query: str, top_k: int = 5,
               mode: str = "hybrid") -> list[RetrievedChunk]:
        """mode: 'bm25' | 'vector' | 'hybrid' (reciprocal rank fusion)."""
        qtokens = tokenize(query)
        if not qtokens:
            return []
        bm25 = self._bm25_scores(qtokens)
        vector = self._vector_scores(qtokens)
        bm25_ranks = self._ranks(bm25)
        vector_ranks = self._ranks(vector)

        fused: dict[int, float] = defaultdict(float)
        if mode in ("bm25", "hybrid"):
            for idx, rank in bm25_ranks.items():
                fused[idx] += 1.0 / (60 + rank)
        if mode in ("vector", "hybrid"):
            for idx, rank in vector_ranks.items():
                fused[idx] += 1.0 / (60 + rank)

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return [RetrievedChunk(self.chunks[i], round(score, 5),
                               bm25_ranks.get(i), vector_ranks.get(i))
                for i, score in ranked[:top_k]]

    def rerank(self, query: str,
               candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Lightweight cross-scorer: query-term coverage + title match.

        A real cross-encoder reads query and chunk together; this
        approximates that signal lexically. It mainly fixes cases where
        fusion promoted a chunk that mentions one query term many times
        over a chunk that covers all of them once.
        """
        qtokens = set(tokenize(query))
        if not qtokens:
            return candidates
        for cand in candidates:
            chunk_tokens = set(tokenize(cand.chunk.text))
            title_tokens = set(tokenize(cand.chunk.title))
            coverage = len(qtokens & chunk_tokens) / len(qtokens)
            title_boost = 0.3 * len(qtokens & title_tokens) / len(qtokens)
            cand.score = round(cand.score + 0.01 * coverage + 0.01 * title_boost, 5)
        return sorted(candidates, key=lambda c: c.score, reverse=True)
