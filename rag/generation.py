"""Groq generation with bounded retry if an answer is cut off."""
from rag.config import MAX_COMPLETION_TOKENS, RETRY_COMPLETION_TOKENS
from rag.prompts import build_messages


def generate_answer(client, model_name, question, chunks,
                    max_tokens=MAX_COMPLETION_TOKENS):
    if not chunks:
        return "I could not find information for that question in the knowledge base."

    messages = build_messages(question, chunks)

    def complete(limit):
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=limit,
        )
        return response.choices[0]

    choice = complete(max_tokens)
    truncated = getattr(choice, "finish_reason", None) == "length"
    if truncated and max_tokens < RETRY_COMPLETION_TOKENS:
        choice = complete(RETRY_COMPLETION_TOKENS)
        truncated = getattr(choice, "finish_reason", None) == "length"

    answer = choice.message.content
    if not answer or not answer.strip():
        raise RuntimeError("The LLM returned an empty response.")
    if truncated:
        return answer.strip() + "\n\n*This response may be incomplete due to the output limit.*"
    return answer.strip()
