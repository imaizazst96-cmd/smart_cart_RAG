"""Offline tests using representative in-memory fakes, not the real data."""
import unittest
from types import SimpleNamespace

import numpy as np

from rag.retrieval import Retriever, validate_artifacts
from rag.prompts import build_context
from rag.pipeline import answer_question


class FakeModel:
    def encode(self, questions, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        v = np.zeros((len(questions), 384), dtype=np.float32)
        v[:, 0] = 1
        return v


class FakeIndex:
    d = 384
    ntotal = 2

    def search(self, vector, k):
        assert vector.dtype == np.float32 and vector.shape == (1, 384)
        return np.array([[0.8, 0.6]])[:, :k], np.array([[1, 0]])[:, :k]


CHUNKS = [
    {"chunk_id": 0, "source": "shipping.pdf", "page": 2, "text": "Delivery."},
    {"chunk_id": 1, "source": "payment.pdf", "page": 1, "text": "COD limit PKR 30,000."},
]


class TestRag(unittest.TestCase):
    def test_retrieval_and_metadata(self):
        r = Retriever(FakeModel(), FakeIndex(), CHUNKS)
        results = r.search("COD limit?", 5)
        self.assertEqual([x["chunk_id"] for x in results], [1, 0])
        self.assertIn("payment.pdf, page 1", build_context(results))
        self.assertNotIn("similarity_score", CHUNKS[1])

    def test_mismatched_artifacts(self):
        with self.assertRaises(ValueError):
            validate_artifacts(FakeIndex(), CHUNKS[:1])
        with self.assertRaises(ValueError):
            validate_artifacts(FakeIndex(), list(reversed(CHUNKS)))

    def test_pipeline(self):
        class Completions:
            def create(self, **kwargs):
                self.messages = kwargs["messages"]
                assert "COD limit PKR 30,000" in self.messages[1]["content"]
                return SimpleNamespace(choices=[
                    SimpleNamespace(message=SimpleNamespace(content="PKR 30,000 [Source 1]"))
                ])
        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        r = Retriever(FakeModel(), FakeIndex(), CHUNKS)
        answer, sources = answer_question("COD limit?", r, client, "test-model")
        self.assertEqual(answer, "PKR 30,000 [Source 1]")
        self.assertEqual(sources[0]["chunk_id"], 1)

    def test_blank_question(self):
        r = Retriever(FakeModel(), FakeIndex(), CHUNKS)
        with self.assertRaises(ValueError):
            r.search("  ")


if __name__ == "__main__":
    unittest.main()
