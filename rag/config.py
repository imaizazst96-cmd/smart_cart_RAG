"""Internal settings; customers do not control retrieval parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VECTOR_DIR = ROOT / "data" / "vector_store"
INDEX_PATH = VECTOR_DIR / "index.faiss"
CHUNKS_PATH = VECTOR_DIR / "chunks.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"
EMBEDDING_DIM = 384

TOP_K = 10
SUBQUERY_K = 5
MAX_SUBQUERIES = 12
MAX_RETRIEVED_CHUNKS = 60
MAX_CONTEXT_CHARS = 65000
# Full context for broad questions ONLY when the knowledge base is compact.
SMALL_CORPUS_MAX_CHUNKS = 80
SMALL_CORPUS_MAX_CHARS = 46000
MAX_QUESTION_CHARS = 5000
MAX_COMPLETION_TOKENS = 1800
COMPLEX_COMPLETION_TOKENS = 5000
RETRY_COMPLETION_TOKENS = 8192
