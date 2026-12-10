"""Answer generation from retrieved chunks.

The default ``ExtractiveGenerator`` needs no model: it picks the sentences from
the retrieved chunks that best cover the query terms and cites where each one
came from. Milestone 4 adds LLM-backed generators behind the same interface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .bm25 import SearchResult
from .tokenizer import tokenize

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

NO_ANSWER = "I could not find an answer to that in the documents."


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)

    def format(self) -> str:
        """Human-readable answer followed by a numbered source list."""
        lines = [self.text]
        if self.sources:
            lines.append("")
            lines.append("Sources:")
            for i, result in enumerate(self.sources, start=1):
                title = result.chunk.metadata.get("title", result.chunk.doc_id)
                lines.append(
                    f"  [{i}] {title} ({result.chunk.chunk_id}, score {result.score:.2f})"
                )
        return "\n".join(lines)


class Generator(Protocol):
    def generate(self, query: str, results: list[SearchResult]) -> Answer: ...


class ExtractiveGenerator:
    """Builds an answer from the most relevant sentences in the context."""

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def generate(self, query: str, results: list[SearchResult]) -> Answer:
        query_terms = set(tokenize(query))
        if not results or not query_terms:
            return Answer(NO_ANSWER, [])

        # (overlap, chunk score, -position, sentence, source number)
        candidates = []
        position = 0
        for source_no, result in enumerate(results, start=1):
            for sentence in _SENTENCE_SPLIT.split(result.chunk.text):
                sentence = sentence.strip()
                if sentence.startswith("#"):
                    continue  # skip Markdown headings
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap:
                    candidates.append((overlap, result.score, -position, sentence, source_no))
                position += 1

        if not candidates:
            return Answer(NO_ANSWER, results)

        candidates.sort(reverse=True)
        chosen: list[tuple[str, int]] = []
        seen: set[str] = set()
        for _, _, _, sentence, source_no in candidates:
            if sentence in seen:  # overlapping chunks repeat sentences
                continue
            seen.add(sentence)
            chosen.append((sentence, source_no))
            if len(chosen) == self.max_sentences:
                break

        text = " ".join(f"{sentence} [{source_no}]" for sentence, source_no in chosen)
        return Answer(text, results)


GENERATOR_CHOICES = ("auto", "extractive", "claude")


def make_generator(name: str = "auto", **claude_options) -> Generator:
    """Build a generator by name.

    ``auto`` uses Claude when ``ANTHROPIC_API_KEY`` is set and the ``anthropic``
    package is installed, and the extractive generator otherwise.
    """
    if name not in GENERATOR_CHOICES:
        raise ValueError(f"unknown generator {name!r}; choose from {GENERATOR_CHOICES}")
    if name == "auto":
        import importlib.util
        import os

        has_sdk = importlib.util.find_spec("anthropic") is not None
        name = "claude" if os.environ.get("ANTHROPIC_API_KEY") and has_sdk else "extractive"
    if name == "claude":
        from .llm import ClaudeGenerator

        return ClaudeGenerator(**claude_options)
    return ExtractiveGenerator()
