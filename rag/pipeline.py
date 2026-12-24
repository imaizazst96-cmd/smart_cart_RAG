"""Adaptive retrieval with decomposition and bounded compact-corpus coverage."""
import re

from rag.config import (
    TOP_K, SUBQUERY_K, MAX_SUBQUERIES, MAX_RETRIEVED_CHUNKS,
    MAX_CONTEXT_CHARS, SMALL_CORPUS_MAX_CHUNKS, SMALL_CORPUS_MAX_CHARS,
    MAX_QUESTION_CHARS, MAX_COMPLETION_TOKENS, COMPLEX_COMPLETION_TOKENS,
)
from rag.generation import generate_answer
from rag.conversation import rewrite_question, social_reply

# Numbered questions, including markdown ordered lists.
_NUMBERED = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")


def split_questions(question):
    """Return a shared preamble and individual questions, without an API call."""
    matches = list(_NUMBERED.finditer(question))
    if len(matches) >= 2:
        preamble = question[:matches[0].start()].strip()
        parts = [
            question[m.end():matches[i+1].start() if i+1 < len(matches) else len(question)].strip()
            for i, m in enumerate(matches)
        ]
        return preamble, [p for p in parts if p]

    # Retain a leading scenario as a preamble when questions are separated by '?'.
    parts = [p.strip() for p in re.split(r"(?<=\?)\s+|\n+", question) if p.strip()]
    if len(parts) >= 2:
        return "", parts
    return "", [question]


def query_windows(text, retriever):
    """Avoid passing an oversized question to the embedding model."""
    tokenizer = getattr(getattr(retriever, "model", None), "tokenizer", None)
    limit = getattr(getattr(retriever, "model", None), "max_seq_length", 256)
    if tokenizer is not None:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
            capacity = max(16, int(limit) - tokenizer.num_special_tokens_to_add(pair=False))
            if len(ids) <= capacity:
                return [text]
            step = max(1, capacity - 24)
            windows = []
            for start in range(0, len(ids), step):
                end = min(start + capacity, len(ids))
                windows.append(tokenizer.decode(ids[start:end], skip_special_tokens=True))
                if end == len(ids):
                    break
            return windows
        except (AttributeError, TypeError, ValueError):
            pass
    # Fallback for tokenizer implementations without the required methods.
    words = text.split()
    if len(words) <= 85:
        return [text]
    windows = []
    for start in range(0, len(words), 70):
        end = min(start + 85, len(words))
        windows.append(" ".join(words[start:end]))
        if end == len(words):
            break
    return windows


def is_complex(question, parts):
    # Explicit lists, many question marks, or long prose warrant wider coverage.
    return len(parts) >= 3 or question.count("?") >= 3 or len(question.split()) >= 85


def context_cost(chunk):
    # Conservative character-budget estimate including source labels/metadata.
    return len(chunk["text"]) + len(chunk.get("source", "")) + 140


def bounded_compact_corpus(retriever):
    """Return the full compact corpus only if both safety budgets permit it."""
    chunks = getattr(retriever, "chunks", [])
    if not chunks or len(chunks) > SMALL_CORPUS_MAX_CHUNKS:
        return None
    if sum(context_cost(c) for c in chunks) > SMALL_CORPUS_MAX_CHARS:
        return None
    return [c.copy() for c in chunks]


def interleave_results(groups, max_chunks=MAX_RETRIEVED_CHUNKS):
    """Give every subquery a fair chance, deduplicate, and bound the context."""
    results, seen = [], set()
    consumed = 0
    max_depth = max((len(g) for g in groups), default=0)
    for depth in range(max_depth):
        for group in groups:
            if depth >= len(group):
                continue
            chunk = group[depth]
            idx = chunk["chunk_id"]
            if idx in seen:
                continue
            cost = context_cost(chunk)
            if len(results) >= max_chunks:
                return results
            if consumed + cost > MAX_CONTEXT_CHARS:
                continue
            seen.add(idx)
            results.append(chunk)
            consumed += cost
    return results


def retrieve_adaptively(question, retriever, k=TOP_K):
    preamble, parts = split_questions(question)
    complex_request = is_complex(question, parts)

    # Broad questions about a small knowledge base benefit from complete
    # coverage. This branch is bounded and avoids paying for many searches.
    if complex_request:
        full_context = bounded_compact_corpus(retriever)
        if full_context is not None:
            return full_context, True

    if len(parts) == 1 and not complex_request:
        searches = query_windows(question, retriever)
        groups = [retriever.search(q, k=k) for q in searches]
        return interleave_results(groups), False

    # Larger knowledge bases: retrieve independently for individual needs.
    # Add shared scenario to each query when available; windows avoid truncation.
    queries = []
    for part in parts:
        combined = f"{preamble}\n{part}".strip()
        queries.extend(query_windows(combined, retriever))
    if not queries:
        queries = query_windows(question, retriever)
    # Limit latency while retaining the spread of the request (not just its start).
    if len(queries) > MAX_SUBQUERIES:
        positions = [
            round(i * (len(queries) - 1) / (MAX_SUBQUERIES - 1))
            for i in range(MAX_SUBQUERIES)
        ]
        queries = [queries[i] for i in positions]

    groups = [retriever.search(q, k=SUBQUERY_K) for q in queries]
    return interleave_results(groups), complex_request or len(parts) > 1


def answer_question(question, retriever, client, model_name, k=TOP_K, history=None):
    question = question.strip()
    if not question or len(question) > MAX_QUESTION_CHARS:
        raise ValueError("Enter a nonempty question within the length limit.")

    greeting = social_reply(question)
    if greeting is not None:
        return greeting, []

    # The current question remains authoritative. The rewrite is only a way
    # to resolve context for retrieval and generation, not evidence.
    rewritten = rewrite_question(question, history, client, model_name)
    _, original_parts = split_questions(question)
    original_complex = is_complex(question, original_parts)
    if original_complex:
        # A follow-up may be broad; preserve V4's complete compact-corpus path
        # even if the rewriter accidentally shortens its request.
        sources = bounded_compact_corpus(retriever)
        if sources is None:
            sources, _ = retrieve_adaptively(rewritten, retriever, k)
            if rewritten != question:
                original_sources, _ = retrieve_adaptively(question, retriever, k)
                sources = interleave_results([sources, original_sources])
        complex_request = True
    else:
        sources, complex_request = retrieve_adaptively(rewritten, retriever, k)
        # Preserve the user's explicit terms even if the rewrite changes them.
        if rewritten != question:
            original_sources, _ = retrieve_adaptively(question, retriever, k)
            sources = interleave_results([sources, original_sources])

    # On a genuinely small corpus, keep hybrid-ranked hits first, then include
    # every remaining passage within the existing compact-corpus safety budget.
    # A missed top-k match must not conceal a known policy in this demo.
    # Larger corpora retain bounded retrieval rather than sending everything.
    compact = bounded_compact_corpus(retriever)
    if compact is not None:
        seen = {c["chunk_id"] for c in sources}
        sources = sources + [c for c in compact if c["chunk_id"] not in seen]

    # Neither historical assistant answers nor source snippets from previous
    # turns are forwarded as knowledge. Only freshly retrieved passages are.
    if rewritten.strip() == question:
        generation_question = (
            question + "\n\nIf an unspecified product, place or prior reference"
            " is necessary to answer, ask a concise clarification rather than"
            " guessing from the retrieved passages."
        )
    else:
        generation_question = (
            "Customer's current question:\n" + question
            + "\n\nContext-resolved search question:\n" + rewritten
            + "\n\nAnswer the original customer question using the clarified"
              " references only. If any reference remains ambiguous, ask for"
              " clarification. Treat the reference passages as the only factual"
              " evidence, and cite them. Answer every part of the original question."
        )

    generation_question += (
        "\n\nCheck relevant tables and policy exceptions in the supplied passages "
        "before concluding that information is unavailable. Do not request full "
        "addresses or other personal information when the stated city is sufficient. "
        "Do not promise live verification or access to operational systems."
    )
    budget = COMPLEX_COMPLETION_TOKENS if complex_request else MAX_COMPLETION_TOKENS
    answer = generate_answer(client, model_name, generation_question,
                             sources, max_tokens=budget)
    return answer, sources
