"""SmartCart Pakistan customer support demo."""
import os
import logging

import streamlit as st
from groq import Groq, APIConnectionError, APIStatusError, RateLimitError

from rag.config import (
    INDEX_PATH, CHUNKS_PATH, EMBEDDING_MODEL, GROQ_MODEL,
    TOP_K, MAX_QUESTION_CHARS
)
from rag.retrieval import load_retriever
from rag.pipeline import answer_question
from rag.prompts import source_label

st.set_page_config(
    page_title="SmartCart Support", page_icon="🛒", layout="centered"
)
logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def cached_retriever(index_path, chunks_path, model_name, file_versions):
    # file_versions is part of the cache key so changed artifacts reload.
    return load_retriever(index_path, chunks_path, model_name)


def read_setting(name, default=None):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name, default)
    except (FileNotFoundError, KeyError):
        return default


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Retrieved evidence ({len(sources)} passages)"):
        st.caption("Similarity measures relevance, not answer accuracy. "
                   "These are all retrieved passages, not necessarily all cited.")
        for i, chunk in enumerate(sources, start=1):
            st.text(f"Source {i}: {source_label(chunk)}")
            st.caption(f"Cosine similarity: {chunk['similarity_score']:.3f}")
            st.text(chunk["text"])
            if i < len(sources):
                st.divider()


st.title("SmartCart Pakistan")
st.markdown("**Customer support**")
st.caption("Ask about our products, delivery, payments, returns or warranties.")

with st.sidebar:
    st.subheader("Knowledge base")
    st.caption("Fictional training data. No live orders or payments.")
    k = st.slider("Passages to retrieve", min_value=1, max_value=10, value=TOP_K)
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()
    st.caption("Ask self-contained questions. Chat history is displayed, "
               "but earlier turns are not used for retrieval.")

missing = [p.name for p in (INDEX_PATH, CHUNKS_PATH) if not p.is_file()]
if missing:
    st.error("Missing knowledge-base files: " + ", ".join(missing))
    st.info("Copy both files from the same Colab run into data/vector_store/ "
            "and commit them to GitHub.")
    st.stop()

api_key = read_setting("GROQ_API_KEY")
if not api_key:
    st.warning("Set GROQ_API_KEY in Streamlit Secrets before using the chatbot.")
    st.stop()
model_name = read_setting("GROQ_MODEL", GROQ_MODEL)

try:
    versions = tuple((p.stat().st_mtime_ns, p.stat().st_size)
                     for p in (INDEX_PATH, CHUNKS_PATH))
    with st.spinner("Loading the knowledge base…"):
        retriever = cached_retriever(str(INDEX_PATH), str(CHUNKS_PATH),
                                     EMBEDDING_MODEL, versions)
except Exception as exc:
    logger.error("Knowledge base startup failed: %s", type(exc).__name__)
    st.error("Could not load the knowledge base. Check that both files came "
             "from the same Colab run and that the MiniLM model can download.")
    st.stop()

with st.sidebar:
    st.metric("Indexed chunks", retriever.index.ntotal)

if "messages" not in st.session_state:
    st.session_state.messages = []
    with st.chat_message("assistant"):
        st.write("Hi! I can answer questions about SmartCart's products and policies.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("sources", []))

question = st.chat_input(
    "Ask a customer support question…", max_chars=MAX_QUESTION_CHARS
)

if question and question.strip():
    question = question.strip()
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and preparing an answer…"):
                # Keep the API client scoped to this request.
                with Groq(api_key=api_key, timeout=45.0, max_retries=1) as client:
                    answer, sources = answer_question(
                        question, retriever, client, model_name, k=k
                    )
            st.markdown(answer)
            show_sources(sources)
            st.session_state.messages.append({
                "role": "assistant", "content": answer, "sources": sources
            })

        except RateLimitError:
            st.error("The Groq rate limit was reached. Please try again later.")
        except APIConnectionError:
            st.error("Could not connect to Groq. Please try again.")
        except APIStatusError as exc:
            logger.warning("Groq API status: %s", exc.status_code)
            st.error("Groq rejected the request. Check your API key, model access "
                     "and account limits in the app's settings.")
        except Exception as exc:
            logger.error("Request failed: %s", type(exc).__name__)
            st.error("The request could not be completed. Please try again.")

    # Keep a bounded transcript per session.
    st.session_state.messages = st.session_state.messages[-30:]
