# Campus Knowledge Assistant — Hybrid RAG with Citations

Independent portfolio project by Dr. Himanshu Patel (2026).

## Problem
Students and staff need trustworthy answers from fragmented academic and support documents. This project builds a retrieval-augmented generation assistant that answers only with citations to source documents.

## Approach
- Ingest public academic/course documents and synthetic support documents
- Hybrid retrieval: BM25 keyword search + dense vector search
- Cross-encoder reranking of retrieved chunks
- Citation enforcement and refusal for unanswerable questions

## Evaluation
- Context precision and context recall
- Answer faithfulness and citation accuracy
- Refusal accuracy on unanswerable questions
- p50/p95 response latency

## Planned stack
Python, LlamaIndex/LangChain, Qdrant/Chroma, sentence-transformers, FastAPI, Streamlit

## Status
In development. Chunking and retrieval experiments will be documented with measured results.
