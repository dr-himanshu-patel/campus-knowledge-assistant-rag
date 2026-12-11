# Architecture — Campus Knowledge Assistant

Diagrams are Mermaid; GitHub renders them natively.

## 1. System block diagram

```mermaid
flowchart TB
    subgraph Ingest["Ingestion (offline)"]
        DOCS["Campus documents<br/>(synthetic corpus)"]
        CHUNK["Chunking<br/>sentence-aware, overlap"]
        INDEX["Index<br/>BM25 stats + TF-IDF vectors"]
        DOCS --> CHUNK --> INDEX
    end

    subgraph Query["Query path (online)"]
        Q["Student question"]
        BM25["BM25 keyword search"]
        VEC["TF-IDF vector search"]
        FUSE["Reciprocal rank fusion"]
        RERANK["Reranker<br/>term coverage + title boost"]
        GATE{"Top score ≥<br/>refusal threshold?"}
        ANSWER["Extractive answer<br/>quoted sentences + citations"]
        REFUSE["Honest refusal<br/>'not in the documents'"]
        Q --> BM25 --> FUSE
        Q --> VEC --> FUSE
        FUSE --> RERANK --> GATE
        GATE -->|"yes"| ANSWER
        GATE -->|"no"| REFUSE
    end

    INDEX --> BM25
    INDEX --> VEC
    EVAL["Evaluation harness<br/>QA set, ablation, latency"] --> Query
```

## 2. Answering flowchart

```mermaid
flowchart TD
    A["Question received"] --> B["Tokenize, drop stopwords"]
    B --> C["BM25 ranking + vector ranking"]
    C --> D["Fuse rankings (RRF)"]
    D --> E["Rerank top candidates"]
    E --> F{"Best score below<br/>threshold?"}
    F -->|"Yes"| G["Refuse: not covered<br/>by campus documents"]
    F -->|"No"| H["Pick quotable sentences<br/>top doc freely, others need<br/>strong overlap"]
    H --> I["Answer with citation<br/>per quoted sentence"]
```

## 3. Sequence diagram

```mermaid
sequenceDiagram
    participant S as Student
    participant A as Assistant
    participant R as Hybrid Retriever
    participant C as Corpus Index

    S->>A: "How long can I book a library study room?"
    A->>R: search(question)
    R->>C: BM25 scores
    R->>C: TF-IDF cosine scores
    R->>R: RRF fusion + rerank
    R-->>A: library-services chunks (top score 0.039)
    A->>A: Score above refusal threshold
    A->>A: Quote best sentences, attach [library-services]
    A-->>S: "…book online for up to three hours per day. [library-services]"

    S->>A: "What is the cafeteria menu for Friday?"
    A->>R: search(question)
    R-->>A: no chunk above threshold
    A-->>S: "I don't have information about that…"
```

## 4. Component map

| Component | File | Responsibility |
|---|---|---|
| Corpus | `src/campus_assistant/corpus.py` | 12 synthetic campus documents |
| Chunking | `src/campus_assistant/chunking.py` | Sentence-aware chunks with overlap |
| Retrieval | `src/campus_assistant/retrieval.py` | BM25, TF-IDF vectors, RRF fusion, reranker |
| Assistant | `src/campus_assistant/assistant.py` | Cited extractive answers, refusal gate |
| Evaluation | `src/campus_assistant/evaluate.py` | QA set, metrics, ablation, report |
| CLI | `src/campus_assistant/cli.py` | Ask questions, inspect retrieval |
| Tests | `tests/test_assistant.py` | Retrieval, citations, refusals |

## 5. Production evolution path

```mermaid
flowchart LR
    V1["v1 (this repo)<br/>TF-IDF vectors<br/>extractive answers<br/>synthetic corpus"]
    V2["v2<br/>sentence-transformers<br/>cross-encoder reranker<br/>real public corpus"]
    V3["v3<br/>LLM generation with<br/>citation enforcement<br/>vector DB + API + UI"]
    V1 --> V2 --> V3
```

The citation and refusal contract stays fixed across versions; only
the embedding model, reranker, corpus, and generator change.
