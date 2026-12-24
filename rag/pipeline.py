"""Orchestrate retrieval, context augmentation and answer generation."""
from rag.config import TOP_K, MAX_QUESTION_CHARS
from rag.generation import generate_answer


def answer_question(question, retriever, client, model_name, k=TOP_K):
    question = question.strip()
    if not question or len(question) > MAX_QUESTION_CHARS:
        raise ValueError("Enter a nonempty question within the length limit.")

    sources = retriever.search(question, k=k)
    answer = generate_answer(client, model_name, question, sources)
    return answer, sources
