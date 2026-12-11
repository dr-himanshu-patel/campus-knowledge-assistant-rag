"""Ask the campus assistant a question from the command line.

Usage:
    PYTHONPATH=src python -m campus_assistant.cli "How long can I book a study room?"
    PYTHONPATH=src python -m campus_assistant.cli --show-retrieval "tuition payment plan"
"""
from __future__ import annotations

import argparse

from .assistant import CampusAssistant


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--show-retrieval", action="store_true",
                        help="print retrieved chunks and scores")
    args = parser.parse_args()

    assistant = CampusAssistant()
    answer = assistant.ask(args.question)
    print(f"Q: {args.question}\n")
    print(f"A: {answer.text}")
    print(f"\nRefused: {answer.refused} | Citations: {answer.citations}")
    if args.show_retrieval:
        print("\nRetrieved:")
        for r in answer.retrieved:
            print(f"  {r.score:.5f}  {r.chunk.chunk_id}  "
                  f"(bm25_rank={r.bm25_rank}, vector_rank={r.vector_rank})")


if __name__ == "__main__":
    main()
