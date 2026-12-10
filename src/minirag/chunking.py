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
    current: list[str] = []
    current_len = 0
    for word in text.split():
        if current and current_len + 1 + len(word) > chunk_size:
            pieces.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current_len += len(word) + (1 if current else 0)
            current.append(word)
    if current:
        pieces.append(" ".join(current))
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

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0  # length of " ".join(current)

    for piece in _split_into_pieces(text, chunk_size):
        piece_len = len(piece)
        if current and current_len + 1 + piece_len > chunk_size:
            chunks.append(" ".join(current))
            # Carry trailing pieces forward as overlap.
            start = len(current)
            carried_len = 0
            for i in range(len(current) - 1, -1, -1):
                extra = len(current[i]) + (1 if start < len(current) else 0)
                if carried_len + extra > overlap:
                    break
                carried_len += extra
                start = i
            # Drop overlap if it would not leave room for the new piece.
            while start < len(current) and carried_len + 1 + piece_len > chunk_size:
                carried_len -= len(current[start])
                start += 1
                if start < len(current):
                    carried_len -= 1  # separator before the new first piece
            current = current[start:]
            current_len = carried_len
        current_len += piece_len + (1 if current else 0)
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
