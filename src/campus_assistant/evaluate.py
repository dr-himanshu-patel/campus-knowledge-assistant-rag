"""Evaluation: retrieval quality, citations, refusals, latency.

The QA set below is hand-written against the synthetic corpus: each
answerable question names the document(s) that should be retrieved.
Unanswerable questions test the refusal path — a campus assistant that
invents fee deadlines is worse than one that says it doesn't know.

Metrics:
- context_recall@k: gold document appears in top-k retrieved chunks
- context_precision@k: share of top-k chunks from gold documents
- citation_accuracy: cited documents are actually gold documents
- refusal_accuracy: unanswerable questions correctly refused
- false_refusal_rate: answerable questions wrongly refused
- latency p50/p95 per question
- ablation: BM25 only vs vector only vs hybrid (recall@5)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .assistant import CampusAssistant

# (question, gold doc_ids) — empty gold list = unanswerable, must refuse.
QA_SET: list[tuple[str, list[str]]] = [
    ("What does the AI and Data Analytics program cover?",
     ["ai-data-analytics-program"]),
    ("What IELTS score do I need for admission?", ["admissions-requirements"]),
    ("When do applications open for fall intake?", ["admissions-requirements"]),
    ("Can I opt out of health and dental coverage?", ["tuition-and-fees"]),
    ("Are payment plans available for tuition?", ["tuition-and-fees"]),
    ("How do entrance scholarships work?", ["scholarships"]),
    ("How long can I book a library study room?", ["library-services"]),
    ("Can I borrow a laptop from the library?", ["library-services"]),
    ("How do I reset my student account password?", ["it-help-desk"]),
    ("Is multi-factor authentication required for email?", ["it-help-desk"]),
    ("What happens if I cheat on an exam?", ["academic-integrity"]),
    ("How do I appeal an academic integrity decision?", ["academic-integrity"]),
    ("Does the college help with resumes and mock interviews?",
     ["coop-and-careers"]),
    ("Are co-op placements guaranteed?", ["coop-and-careers"]),
    ("When do residence applications open?", ["student-housing"]),
    ("What should I check before signing a private lease?", ["student-housing"]),
    ("What grade do I need to pass a course?", ["exam-schedule"]),
    ("Can I defer a final exam for medical reasons?", ["exam-schedule"]),
    ("How do I arrange extra exam time for a disability?",
     ["accessibility-services"]),
    ("Do capstone projects with health data need ethics review?",
     ["research-ethics"]),
    # Unanswerable: not in the corpus, must refuse.
    ("What is the cafeteria menu for Friday?", []),
    ("Who won the hockey game last night?", []),
    ("What is the dean's home phone number?", []),
    ("How much does parking cost per month?", []),
    ("What flights go to Toronto this weekend?", []),
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def run_evaluation(top_k: int = 5) -> dict:
    assistant = CampusAssistant()
    answerable = [(q, g) for q, g in QA_SET if g]
    unanswerable = [(q, g) for q, g in QA_SET if not g]

    recalls, precisions, citation_hits, citation_total = [], [], 0, 0
    false_refusals = 0
    latencies_ms: list[float] = []

    for question, gold in answerable:
        start = time.perf_counter()
        answer = assistant.ask(question, top_k=top_k)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        retrieved_docs = [r.chunk.doc_id for r in answer.retrieved]
        recalls.append(1.0 if any(d in gold for d in retrieved_docs) else 0.0)
        precisions.append(
            sum(1 for d in retrieved_docs if d in gold) / max(len(retrieved_docs), 1))
        if answer.refused:
            false_refusals += 1
        for cited in answer.citations:
            citation_total += 1
            citation_hits += cited in gold

    correct_refusals = sum(
        1 for q, _ in unanswerable if assistant.ask(q, top_k=top_k).refused)

    # Ablation: does hybrid actually help on this corpus?
    ablation = {}
    for mode in ("bm25", "vector", "hybrid"):
        hits = 0
        for question, gold in answerable:
            results = assistant.retriever.search(question, top_k=top_k, mode=mode)
            hits += any(r.chunk.doc_id in gold for r in results)
        ablation[mode] = round(hits / len(answerable), 3)

    return {
        "questions": len(QA_SET),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "chunks_indexed": len(assistant.chunks),
        f"context_recall@{top_k}": round(sum(recalls) / len(recalls), 3),
        f"context_precision@{top_k}": round(sum(precisions) / len(precisions), 3),
        "citation_accuracy": round(citation_hits / max(citation_total, 1), 3),
        "refusal_accuracy": round(correct_refusals / len(unanswerable), 3),
        "false_refusal_rate": round(false_refusals / len(answerable), 3),
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
        "ablation_recall@5": ablation,
    }


def write_report(metrics: dict, out_dir: str = "reports") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(metrics, indent=2))
    lines = [
        "# Evaluation Report — Campus Knowledge Assistant",
        "",
        f"Hand-written QA set: **{metrics['questions']} questions** "
        f"({metrics['answerable']} answerable, {metrics['unanswerable']} "
        f"unanswerable) over {metrics['chunks_indexed']} indexed chunks "
        "from a synthetic campus corpus.",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Context recall@5 | {metrics['context_recall@5']:.1%} |",
        f"| Context precision@5 | {metrics['context_precision@5']:.1%} |",
        f"| Citation accuracy | {metrics['citation_accuracy']:.1%} |",
        f"| Refusal accuracy (unanswerable) | {metrics['refusal_accuracy']:.1%} |",
        f"| False refusal rate (answerable) | {metrics['false_refusal_rate']:.1%} |",
        f"| Latency p50 / p95 | {metrics['latency_p50_ms']} ms / "
        f"{metrics['latency_p95_ms']} ms |",
        "",
        "## Ablation — recall@5 by retrieval mode",
        "",
        "| Mode | Recall@5 |",
        "|---|---|",
    ]
    for mode, value in metrics["ablation_recall@5"].items():
        lines.append(f"| {mode} | {value:.1%} |")
    lines += [
        "",
        "## Limitations",
        "",
        "- Synthetic corpus written for this project; real campus sites are",
        "  larger, messier, and change often. Numbers will drop.",
        "- TF-IDF vectors stand in for neural embeddings; a cross-encoder",
        "  reranker and sentence-transformers are the planned upgrade.",
        "- Extractive answers cannot hallucinate beyond the corpus, but",
        "  they also cannot synthesize across documents like an LLM can.",
        "- QA set is small (25 questions) and written by the same person",
        "  who wrote the corpus, so treat results as a smoke test of the",
        "  pipeline, not a benchmark claim.",
    ]
    path = out / "evaluation.md"
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    m = run_evaluation()
    p = write_report(m)
    print(json.dumps(m, indent=2))
    print(f"\nReport written to {p}")
