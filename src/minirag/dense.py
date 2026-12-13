"""Embedding-based dense retrieval with cosine similarity, and JSON persistence.

Any object with ``name``, ``dim``, ``config()`` and ``embed(texts)`` can serve
as an embedder. The built-in :class:`HashingEmbedder` needs no third-party
packages: it hashes words and character n-grams into a fixed-size vector, so
texts that share words or word pieces ("planet" / "planetary") end up close.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Protocol

from .bm25 import SearchResult
from .documents import Chunk
from .tokenizer import tokenize

DENSE_FORMAT_VERSION = 1


class Embedder(Protocol):
    name: str
    dim: int

    def config(self) -> dict:
        """Settings needed to rebuild this embedder when an index is loaded."""
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector of length ``dim`` per text."""
        ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors (0.0 if either is all zeros)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class HashingEmbedder:
    """Feature-hashing embedder over words and character n-grams.

    Each feature is hashed (with a stable hash) to one of ``dim`` buckets and
    a sign, weighted by ``1 + log(count)``, and the vector is L2-normalized.
    """

    name = "hashing"

    def __init__(self, dim: int = 512, ngram: int = 3, char_weight: float = 0.5) -> None:
        if dim <= 0 or ngram <= 0:
            raise ValueError("dim and ngram must be positive")
        self.dim = dim
        self.ngram = ngram
        self.char_weight = char_weight

    def config(self) -> dict:
        return {"dim": self.dim, "ngram": self.ngram, "char_weight": self.char_weight}

    def _features(self, text: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for token in tokenize(text):
            padded = f"<{token}>"
            grams = [padded[i : i + self.ngram] for i in range(max(1, len(padded) - self.ngram + 1))]
            for feature in ["w:" + token] + ["c:" + g for g in grams]:
                counts[feature] = counts.get(feature, 0) + 1
        return counts

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for feature, count in self._features(text).items():
                weight = 1.0 if feature.startswith("w:") else self.char_weight
                bucket, sign = self._bucket(feature)
                vector[bucket] += sign * weight * (1.0 + math.log(count))
            vectors.append(_normalize(vector))
        return vectors


EMBEDDERS: dict[str, type] = {HashingEmbedder.name: HashingEmbedder}


def make_embedder(name: str, config: dict | None = None) -> Embedder:
    """Build a registered embedder by name."""
    try:
        cls = EMBEDDERS[name]
    except KeyError:
        raise ValueError(f"Unknown embedder: {name}") from None
    return cls(**(config or {}))


class DenseIndex:
    """An in-memory vector index searched by cosine similarity.

    Results scoring at or below ``min_score`` are dropped, so a query that
    shares nothing with the corpus returns no chunks.
    """

    def __init__(self, embedder: Embedder | None = None, min_score: float = 0.1) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.min_score = min_score
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk]) -> None:
        """Embed and add chunks to the index."""
        if not chunks:
            return
        vectors = self.embedder.embed([c.text for c in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("embedder returned the wrong number of vectors")
        self.chunks.extend(chunks)
        self.vectors.extend(vectors)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return up to ``top_k`` chunks scoring above ``min_score``, best first."""
        if not query.strip() or not self.chunks:
            return []
        query_vector = self.embedder.embed([query])[0]
        scored = [
            SearchResult(chunk, s)
            for chunk, vector in zip(self.chunks, self.vectors)
            if (s := cosine(query_vector, vector)) > self.min_score
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "type": "dense",
            "version": DENSE_FORMAT_VERSION,
            "embedder": {"name": self.embedder.name, "config": self.embedder.config()},
            "min_score": self.min_score,
            "chunks": [c.to_dict() for c in self.chunks],
            "vectors": [[round(x, 6) for x in v] for v in self.vectors],
        }

    @classmethod
    def from_dict(cls, data: dict, embedder: Embedder | None = None) -> "DenseIndex":
        """Rebuild an index; pass ``embedder`` to use one that is not registered."""
        if data.get("type") != "dense" or data.get("version") != DENSE_FORMAT_VERSION:
            raise ValueError(f"Unsupported dense index: {data.get('type')} v{data.get('version')}")
        spec = data["embedder"]
        if embedder is None:
            embedder = make_embedder(spec["name"], spec.get("config"))
        elif embedder.name != spec["name"]:
            raise ValueError(f"Index was built with embedder {spec['name']!r}")
        index = cls(embedder=embedder, min_score=data.get("min_score", 0.1))
        index.chunks = [Chunk.from_dict(c) for c in data["chunks"]]
        index.vectors = [list(v) for v in data["vectors"]]
        if len(index.chunks) != len(index.vectors):
            raise ValueError("Corrupt dense index: chunk and vector counts differ")
        return index

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> "DenseIndex":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), embedder)
