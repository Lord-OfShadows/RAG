"""Prompt template that grounds LLM answers in retrieved context."""

from __future__ import annotations

from .bm25 import SearchResult

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite the passages you rely on with their numbers in square brackets, like [1]. "
    "If the passages do not contain the answer, say that you could not find it "
    "in the documents instead of guessing."
)


def format_context(results: list[SearchResult]) -> str:
    """Render retrieved chunks as numbered passages with their titles."""
    blocks = []
    for i, result in enumerate(results, start=1):
        title = result.chunk.metadata.get("title", result.chunk.doc_id)
        blocks.append(f"[{i}] {title}\n{result.chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, results: list[SearchResult]) -> str:
    """The user turn: context passages first, then the question."""
    return (
        f"<context>\n{format_context(results)}\n</context>\n\n"
        f"Question: {query}"
    )
