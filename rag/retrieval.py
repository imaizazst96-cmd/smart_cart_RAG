"""Hybrid FAISS/BM25 retrieval with adjacent PDF-page context expansion."""
import json
import math
import re
from collections import Counter, defaultdict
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


# Common question words do not help identify the relevant policy.
_STOP = frozenset("""
a an the is are was were be been being do does did can could would should
may might will shall i me my we us our you your yours it its they their
what which who whom how when where why to of for from in on at by with
and or if as that this these those have has had about please tell
""".split())


def tokenize(text):
    # Keep product IDs and digits; ignore case and punctuation.
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


class BM25:
    """Build an in-memory keyword index without new dependencies."""
    def __init__(self, chunks, k1=1.5, b=0.75):
        docs = [tokenize(chunk["text"]) for chunk in chunks]
        avg_len = sum(map(len, docs)) / len(docs) or 1.0
        postings = defaultdict(list)
        for idx, tokens in enumerate(docs):
            length_norm = k1 * (1 - b + b * len(tokens) / avg_len)
            for term, freq in Counter(tokens).items():
                weight = freq * (k1 + 1) / (freq + length_norm)
                postings[term].append((idx, weight))
        self.postings = {
            term: (math.log1p((len(docs) - len(hits) + 0.5) /
                              (len(hits) + 0.5)), hits)
            for term, hits in postings.items()
        }

    def rank(self, question):
        query = set(tokenize(question))
        query -= _STOP
        scores = defaultdict(float)
        for term in sorted(query):
            if term in self.postings:
                idf, hits = self.postings[term]
                for idx, weight in hits:
                    scores[idx] += idf * weight
        return sorted(scores, key=lambda idx: (-scores[idx], idx))


def fuse_rankings(semantic, lexical, k):
    """RRF across both candidate lists; retain the best of each when k >= 2."""
    fused = defaultdict(float)
    for ranking in (semantic, lexical):
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] += 1.0 / (60 + rank)
    ranked = sorted(fused, key=lambda idx: (-fused[idx], idx))
    # Put the strongest keyword and semantic hits early in the context;
    # fill remaining slots by reciprocal rank fusion.
    selected = []
    if k >= 2:
        for ranking in (lexical, semantic):
            if ranking and ranking[0] not in selected:
                selected.append(ranking[0])
    for idx in ranked:
        if len(selected) >= k:
            break
        if idx not in selected:
            selected.append(idx)
    return selected


def build_page_neighbors(chunks):
    """Map each PDF chunk to its immediate neighbors on the same page."""
    pages = defaultdict(list)
    for idx, chunk in enumerate(chunks):
        if chunk["source"].lower().endswith(".pdf") and chunk.get("page") is not None:
            pages[(chunk["source"], chunk["page"])].append(idx)
    neighbors = {}
    for ids in pages.values():
        for pos, idx in enumerate(ids):
            neighbors[idx] = ids[max(0, pos - 1):pos] + ids[pos + 1:pos + 2]
    return neighbors


def expand_page_context(selected, neighbors, valid_ids):
    """Add at most two same-page neighbors per seed, without duplicates."""
    expanded = []
    seen = set()
    for idx in selected:
        for candidate in [idx, *neighbors.get(idx, [])]:
            if candidate in valid_ids and candidate not in seen:
                seen.add(candidate)
                expanded.append(candidate)
    return expanded


class Retriever:
    def __init__(self, model, index, chunks):
        validate_artifacts(index, chunks)
        self.model = model
        self.index = index
        self.chunks = chunks
        self._lock = Lock()
        self._bm25 = BM25(chunks)
        self._page_neighbors = build_page_neighbors(chunks)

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
            # Our small, exact FlatIP index can return all cosine scores.
            # This keeps the displayed cosine score accurate even for a
            # passage selected by keyword search rather than FAISS's top k.
            scores, ids = self.index.search(vector, self.index.ntotal)

        cosine = {
            int(idx): float(score)
            for score, idx in zip(scores[0], ids[0])
            if 0 <= int(idx) < len(self.chunks)
        }
        candidate_count = min(len(self.chunks), max(20, 4 * k))
        semantic = list(cosine)[:candidate_count]
        lexical = [
            idx for idx in self._bm25.rank(question) if idx in cosine
        ][:candidate_count]
        selected = fuse_rankings(semantic, lexical, k)
        # Page-split tables may hold the answer in a neighboring passage.
        # k is the number of search hits; expansion may add more evidence.
        selected = expand_page_context(selected, self._page_neighbors, cosine)

        results = []
        for idx in selected:
            result = self.chunks[idx].copy()
            # Still the real cosine similarity, NOT the RRF rank score.
            result["similarity_score"] = cosine[idx]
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
