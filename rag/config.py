"""Shared settings. No API keys are stored in source code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VECTOR_DIR = ROOT / "data" / "vector_store"
INDEX_PATH = VECTOR_DIR / "index.faiss"
CHUNKS_PATH = VECTOR_DIR / "chunks.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"
EMBEDDING_DIM = 384
TOP_K = 5
MAX_QUESTION_CHARS = 1500
MAX_COMPLETION_TOKENS = 1200
