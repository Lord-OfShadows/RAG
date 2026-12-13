"""The RAG pipeline: ingest -> index -> retrieve -> generate."""

from __future__ import annotations

from pathlib import Path

from .bm25 import BM25Index, SearchResult
from .chunking import chunk_documents
from .documents import load_directory
from .generator import Answer, ExtractiveGenerator, Generator
from .retrieval import Retriever, load_index


class RAGPipeline:
    def __init__(
        self,
        index: Retriever | None = None,
        generator: Generator | None = None,
        top_k: int = 3,
    ) -> None:
        self.index = index if index is not None else BM25Index()
        self.generator = generator or ExtractiveGenerator()
        self.top_k = top_k

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        chunk_size: int = 500,
        overlap: int = 100,
        **kwargs,
    ) -> "RAGPipeline":
        pipeline = cls(**kwargs)
        pipeline.ingest(directory, chunk_size=chunk_size, overlap=overlap)
        return pipeline

    @classmethod
    def from_index_file(cls, path: str | Path, **kwargs) -> "RAGPipeline":
        return cls(index=load_index(path), **kwargs)

    def ingest(self, directory: str | Path, chunk_size: int = 500, overlap: int = 100) -> int:
        """Load, chunk and index every document in a directory.

        Returns the number of chunks added.
        """
        chunks = chunk_documents(load_directory(directory), chunk_size, overlap)
        self.index.add(chunks)
        return len(chunks)

    def save(self, path: str | Path) -> None:
        self.index.save(path)

    def retrieve(self, query: str) -> list[SearchResult]:
        return self.index.search(query, top_k=self.top_k)

    def ask(self, query: str) -> Answer:
        return self.generator.generate(query, self.retrieve(query))
