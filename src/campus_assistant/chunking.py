"""Chunking: split documents into retrievable pieces.

Small corpus, so I keep this simple: split on sentence boundaries and
pack sentences into chunks of roughly `max_words`, with one sentence of
overlap so an answer that straddles a boundary is not lost.

Chunk size is a real trade-off I want to measure later: smaller chunks
retrieve more precisely, bigger chunks give the answer step more context.
The evaluation harness makes that measurable instead of a matter of taste.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import Document

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str


def chunk_document(doc: Document, max_words: int = 60) -> list[Chunk]:
    sentences = [s.strip() for s in _SENTENCE.split(doc.text.strip()) if s.strip()]
    chunks: list[Chunk] = []
    current: list[str] = []
    words = 0
    for sentence in sentences:
        n = len(sentence.split())
        if current and words + n > max_words:
            chunks.append(_make(doc, len(chunks), current))
            current = [current[-1]]  # one-sentence overlap
            words = len(current[0].split())
        current.append(sentence)
        words += n
    if current:
        chunks.append(_make(doc, len(chunks), current))
    return chunks


def _make(doc: Document, index: int, sentences: list[str]) -> Chunk:
    return Chunk(chunk_id=f"{doc.doc_id}#{index}", doc_id=doc.doc_id,
                 title=doc.title, text=" ".join(sentences))


def chunk_corpus(docs: list[Document], max_words: int = 60) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, max_words))
    return out
