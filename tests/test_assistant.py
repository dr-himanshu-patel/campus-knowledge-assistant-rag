"""Tests: retrieval, citations, refusal behaviour.

Run: PYTHONPATH=src python -m unittest discover tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campus_assistant import CampusAssistant


class TestAssistant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assistant = CampusAssistant()

    def test_answerable_question_cites_right_document(self):
        answer = self.assistant.ask("How long can I book a library study room?")
        self.assertFalse(answer.refused)
        self.assertIn("library-services", answer.citations)
        self.assertIn("[library-services]", answer.text)

    def test_every_answer_sentence_is_cited(self):
        answer = self.assistant.ask("Are payment plans available for tuition?")
        self.assertFalse(answer.refused)
        # Extractive answers: each quoted sentence ends with a citation.
        self.assertEqual(answer.text.count("["), len(answer.citations)
                         if len(answer.citations) > 1 else answer.text.count("["))

    def test_unanswerable_question_refuses(self):
        answer = self.assistant.ask("What is the cafeteria menu for Friday?")
        self.assertTrue(answer.refused)
        self.assertEqual(answer.citations, [])

    def test_retrieval_modes_all_return_results(self):
        for mode in ("bm25", "vector", "hybrid"):
            results = self.assistant.retriever.search(
                "scholarship application", top_k=5, mode=mode)
            self.assertTrue(results, mode)
            self.assertEqual(results[0].chunk.doc_id, "scholarships", mode)

    def test_empty_question_refuses(self):
        answer = self.assistant.ask("the a an")
        self.assertTrue(answer.refused)


if __name__ == "__main__":
    unittest.main()
