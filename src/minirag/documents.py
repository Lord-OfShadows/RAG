"""Document and chunk data models, plus a loader for text files on disk."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS = (".txt", ".md")


@dataclass
class Document:
    """A whole source document."""

    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """A piece of a document that gets indexed and retrieved."""

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            text=data["text"],
            metadata=dict(data.get("metadata", {})),
        )


def _title_from_text(text: str, fallback: str) -> str:
    """Use the first Markdown heading as the title, if there is one."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or fallback
        if stripped:
            break
    return fallback


def load_document(path: str | Path, root: str | Path | None = None) -> Document:
    """Load a single text or Markdown file as a Document."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix} ({path})")
    text = path.read_text(encoding="utf-8")
    doc_id = path.relative_to(root).as_posix() if root else path.name
    return Document(
        doc_id=doc_id,
        text=text,
        metadata={"source": str(path), "title": _title_from_text(text, path.stem)},
    )


def load_directory(directory: str | Path) -> list[Document]:
    """Recursively load every supported file under a directory, sorted by path."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    paths = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return [load_document(p, root=directory) for p in paths]
