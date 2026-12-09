"""Okapi BM25 index over chunks, with JSON persistence."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .documents import Chunk
from .tokenizer import tokenize

INDEX_FORMAT_VERSION = 1


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class BM25Index:
    """An in-memory BM25 index.

    ``k1`` controls term-frequency saturation and ``b`` controls how strongly
    scores are normalized by chunk length.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self._term_freqs: list[Counter] = []
        self._doc_lengths: list[int] = []
        self._doc_freqs: Counter = Counter()

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def avg_length(self) -> float:
        if not self._doc_lengths:
            return 0.0
        return sum(self._doc_lengths) / len(self._doc_lengths)

    def add(self, chunks: list[Chunk]) -> None:
        """Add chunks to the index."""
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            freqs = Counter(tokens)
            self.chunks.append(chunk)
            self._term_freqs.append(freqs)
            self._doc_lengths.append(len(tokens))
            self._doc_freqs.update(freqs.keys())

    def idf(self, term: str) -> float:
        """BM25 inverse document frequency (always non-negative)."""
        n = len(self.chunks)
        df = self._doc_freqs.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str], index: int) -> float:
        freqs = self._term_freqs[index]
        length = self._doc_lengths[index]
        avg = self.avg_length or 1.0
        total = 0.0
        for term in query_tokens:
            tf = freqs.get(term, 0)
            if tf == 0:
                continue
            norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / avg))
            total += self.idf(term) * norm
        return total

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return up to ``top_k`` chunks with a positive score, best first."""
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []
        scored = [
            SearchResult(chunk, s)
            for i, chunk in enumerate(self.chunks)
            if (s := self.score(query_tokens, i)) > 0
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": INDEX_FORMAT_VERSION,
            "k1": self.k1,
            "b": self.b,
            "chunks": [c.to_dict() for c in self.chunks],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BM25Index":
        if data.get("version") != INDEX_FORMAT_VERSION:
            raise ValueError(f"Unsupported index version: {data.get('version')}")
        index = cls(k1=data["k1"], b=data["b"])
        index.add([Chunk.from_dict(c) for c in data["chunks"]])
        return index

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
