"""Split documents into overlapping, size-bounded chunks.

Strategy: break the text into paragraphs (blank-line separated). Paragraphs
that are too long are broken into sentences, and sentences that are still too
long are broken into word windows. The resulting pieces are then packed into
chunks of at most ``chunk_size`` characters. Consecutive chunks share trailing
pieces totalling at most ``overlap`` characters, so context is not lost at
chunk boundaries.
"""

from __future__ import annotations

import re

from .documents import Chunk, Document

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_words(text: str, chunk_size: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= chunk_size or not current:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _split_into_pieces(text: str, chunk_size: int) -> list[str]:
    """Break text into pieces that are each at most ``chunk_size`` chars
    (except single words longer than that, which are kept whole)."""
    pieces: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if len(paragraph) <= chunk_size:
            pieces.append(paragraph)
            continue
        for sentence in _SENTENCE_SPLIT.split(paragraph):
            if len(sentence) <= chunk_size:
                pieces.append(sentence)
            else:
                pieces.extend(_split_words(sentence, chunk_size))
    return pieces


def split_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into chunks of at most ``chunk_size`` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    pieces = _split_into_pieces(text, chunk_size)
    chunks: list[str] = []
    current: list[str] = []

    def length(parts: list[str]) -> int:
        return sum(len(p) for p in parts) + max(len(parts) - 1, 0)

    for piece in pieces:
        if current and length(current + [piece]) > chunk_size:
            chunks.append(" ".join(current))
            # Carry trailing pieces forward as overlap.
            carried: list[str] = []
            for prev in reversed(current):
                if length([prev] + carried) > overlap:
                    break
                carried.insert(0, prev)
            # Drop overlap if it would not leave room for the new piece.
            while carried and length(carried + [piece]) > chunk_size:
                carried.pop(0)
            current = carried
        current.append(piece)

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(
    document: Document, chunk_size: int = 500, overlap: int = 100
) -> list[Chunk]:
    """Split a Document into Chunks that inherit its metadata."""
    texts = split_text(document.text, chunk_size=chunk_size, overlap=overlap)
    return [
        Chunk(
            chunk_id=f"{document.doc_id}#{i}",
            doc_id=document.doc_id,
            text=text,
            metadata={**document.metadata, "chunk_index": i},
        )
        for i, text in enumerate(texts)
    ]


def chunk_documents(
    documents: list[Document], chunk_size: int = 500, overlap: int = 100
) -> list[Chunk]:
    """Chunk every document, preserving document order."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size, overlap))
    return chunks
