SMARTCART V5 CONVERSATIONAL RAG UPDATE
====================================
Prerequisite: V4 update already deployed.
Replace app.py at the GitHub repository root.
Replace rag/pipeline.py.
Add rag/conversation.py (new).
Commit the three Python files before testing; do not upload the ZIP itself.
Keep rag/config.py, generation.py, prompts.py, retrieval.py and __init__.py
from V4. The FAISS index, chunks.json, requirements, and secrets stay unchanged.

V5 remembers recent messages inside each Streamlit session. It rewrites
follow-up questions into standalone retrieval queries using Groq. On a new
conversation, the original question goes directly through the V4 pipeline.
Greetings and thanks are answered locally. Recent context is limited to
eight messages and 6,000 characters. Earlier assistant answers are not used
as factual evidence; each substantive turn retrieves fresh documents.
Source rendering accepts both [Source n] and the model's numbered 【n】 format.
Clear conversation removes that session's transcript. Browser refresh or
session expiration may lose memory; there is no persistent database.
Follow-ups normally incur one additional Groq API call for query rewriting.
Use complete questions when starting a new topic. Ambiguous references may
require clarification. Offline tests use mocked Groq/index objects; live
deployment and actual model behavior still require validation.

Smoke test: ask the price of SmartBeat X1, then "What about its warranty?",
then "I live in Mingora, how much is delivery?", then "What is the total?"
Expected: 4500 PKR, 12 months, 250 PKR, 4750 PKR.
Then clear conversation and ask "What about its warranty?" — should not
retain the earlier product. Ask a new standalone power-bank question.
