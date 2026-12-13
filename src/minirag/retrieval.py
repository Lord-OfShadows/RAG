"""The retriever interface shared by BM25 and dense indexes, and index loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .bm25 import BM25Index, SearchResult
from .documents import Chunk
from .dense import DenseIndex

RETRIEVER_CHOICES = ("bm25", "dense")


class Retriever(Protocol):
    def __len__(self) -> int: ...

    def add(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]: ...

    def save(self, path: str | Path) -> None: ...


def make_retriever(kind: str = "bm25") -> Retriever:
    """Build an empty index of the given kind."""
    if kind == "bm25":
        return BM25Index()
    if kind == "dense":
        return DenseIndex()
    raise ValueError(f"Unknown retriever: {kind}")


def load_index(path: str | Path) -> Retriever:
    """Load a saved index, detecting whether it is BM25 or dense."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("type") == "dense":
        return DenseIndex.from_dict(data)
    return BM25Index.from_dict(data)
