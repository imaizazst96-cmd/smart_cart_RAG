SMARTCART V4 UPDATE
===================
Replace app.py at the GitHub repository root, and all five .py files in rag/
with the corresponding files in this update. Preserve rag/__init__.py.
Upload the actual files, not the ZIP. Commit all six changes before testing.
Do not replace data/vector_store/index.faiss or chunks.json.
Requirements and Groq secrets stay unchanged.

V4 removes the customer-facing retrieval slider and sets a private default
of 10 search hits. A compound request automatically triggers wider coverage:
for the current compact synthetic knowledge base, every passage is supplied
within an explicit corpus size budget; larger datasets use separate searches
and round-robin deduplication. PDF page-neighbor expansion remains in place.
Responses use larger completion budgets for multi-part inquiries, and one
retry if the API reports a length truncation. The app displays cited evidence,
not technical scores. Standard questions use hybrid search. These rules
are heuristic and bounded; production corpus access control and evaluation
remain necessary. Larger context can consume more Groq input tokens.

Reboot Streamlit after committing if it does not reload immediately.
Repeat the 11-part stress test, then a simple customer question.
