import unittest
from pathlib import Path

from findoc_agent.agent import FinDocAgent, load_index, route
from findoc_agent.retrieval import chunk_document, tokenize

DATA = Path(__file__).parent.parent / "data" / "sample_docs.json"


class TestRetrieval(unittest.TestCase):
    def test_tokenize_drops_stopwords(self):
        self.assertEqual(tokenize("What is a credit score?"), ["credit", "score"])

    def test_chunking_overlaps(self):
        text = " ".join(f"Sentence number {i} has some words in it." for i in range(30))
        chunks = chunk_document("d", "t", text)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].citation, "[d#0]")


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = FinDocAgent(load_index(DATA))

    def test_router(self):
        self.assertEqual(route("Compare SIP and FD"), "compare")
        self.assertEqual(route("Summarize the loan policy"), "summarize")
        self.assertEqual(route("What is an EMI?"), "qa")

    def test_answer_has_citation(self):
        result = self.agent.ask("What affects my credit score?")
        self.assertTrue(result["sources"])
        self.assertIn("[credit-score#", result["answer"])

    def test_guardrail_refuses_unknown(self):
        result = self.agent.ask("What is the capital of France?")
        self.assertEqual(result["sources"], [])
        self.assertIn("will not guess", result["answer"])


if __name__ == "__main__":
    unittest.main()
