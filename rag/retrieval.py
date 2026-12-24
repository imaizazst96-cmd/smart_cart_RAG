"""Load existing Colab artifacts and search with the same embedding model."""
import json
from threading import Lock

import numpy as np

from rag.config import EMBEDDING_DIM, TOP_K


def validate_artifacts(index, chunks, expected_dim=EMBEDDING_DIM):
    """Check the basic invariants required by the Colab indexing workflow."""
    if index.d != expected_dim:
        raise ValueError(f"Expected {expected_dim} dimensions; found {index.d}.")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks.json must contain a nonempty list.")
    if index.ntotal != len(chunks):
        raise ValueError("FAISS count does not match the JSON chunk count.")
    for i, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or chunk.get("chunk_id") != i:
            raise ValueError(f"Chunk IDs must match index positions. Check row {i}.")
        if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
            raise ValueError(f"Missing text at chunk {i}.")
        if not isinstance(chunk.get("source"), str) or not chunk["source"].strip():
            raise ValueError(f"Missing source at chunk {i}.")


class Retriever:
    def __init__(self, model, index, chunks):
        validate_artifacts(index, chunks)
        self.model = model
        self.index = index
        self.chunks = chunks
        self._lock = Lock()

    def search(self, question, k=TOP_K):
        question = question.strip()
        if not question:
            raise ValueError("Enter a question.")
        k = min(max(1, int(k)), self.index.ntotal)

        # Same MiniLM model and normalization as the Colab index.
        # Serialize shared CPU model use across Streamlit sessions.
        with self._lock:
            vector = self.model.encode(
                [question], convert_to_numpy=True, normalize_embeddings=True
            )
            vector = np.ascontiguousarray(vector, dtype=np.float32)
            if vector.shape != (1, self.index.d):
                raise ValueError("Query embedding dimension mismatch.")
            if not np.isfinite(vector).all() or not np.allclose(
                np.linalg.norm(vector, axis=1), 1.0, atol=1e-4
            ):
                raise ValueError("Query embedding is not a valid unit vector.")
            scores, ids = self.index.search(vector, k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if 0 <= int(idx) < len(self.chunks):
                result = self.chunks[int(idx)].copy()
                result["similarity_score"] = float(score)
                results.append(result)
        return results


def load_retriever(index_path, chunks_path, embedding_model):
    """Only load the user's trusted, locally generated FAISS binary."""
    import faiss
    from sentence_transformers import SentenceTransformer

    with open(chunks_path, encoding="utf-8") as file:
        chunks = json.load(file)
    index = faiss.read_index(str(index_path))
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError("Expected the IndexFlatIP index created in Colab.")
    validate_artifacts(index, chunks)

    model = SentenceTransformer(embedding_model, device="cpu")
    if model.get_sentence_embedding_dimension() != index.d:
        raise ValueError("Embedding model does not match the FAISS dimensions.")
    return Retriever(model, index, chunks)
