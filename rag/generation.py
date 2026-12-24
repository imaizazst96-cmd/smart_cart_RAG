"""Groq client logic kept independent from Streamlit."""
from rag.config import MAX_COMPLETION_TOKENS
from rag.prompts import build_messages


def generate_answer(client, model_name, question, chunks):
    if not chunks:
        return "I could not find information for that question in the knowledge base."

    response = client.chat.completions.create(
        model=model_name,
        messages=build_messages(question, chunks),
        temperature=0.2,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
    )
    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("The LLM returned an empty response.")
    return answer.strip()
