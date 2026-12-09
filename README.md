# MiniRAG

A small, dependency-free Retrieval-Augmented Generation (RAG) toolkit in Python.

MiniRAG ingests a folder of text/Markdown documents, splits them into chunks,
indexes them with BM25, and answers questions by retrieving the most relevant
chunks and composing an answer with source citations.

See [docs/PLAN.md](docs/PLAN.md) for the roadmap and milestones.

## How it works

```
documents (.txt/.md) -> chunker -> BM25 index -> top-k chunks -> generator -> cited answer
```

| Module | Role |
| --- | --- |
| `documents.py` | Loads files into `Document`s; `Chunk` data model |
| `chunking.py` | Paragraph/sentence-aware splitting with overlap |
| `tokenizer.py` | Lowercasing, stopword removal, light stemming |
| `bm25.py` | BM25 index with search and JSON save/load |
| `generator.py` | Extractive answer generator with `[n]` citations |
| `pipeline.py` | `RAGPipeline`: ingest, retrieve, ask |
| `cli.py` | `minirag ingest` / `minirag query` |

## Setup

Requires Python 3.10+. The core library has no runtime dependencies.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```bash
# Build an index from the sample corpus
minirag ingest data/sample_docs

# Ask a question
minirag query "Which planet is the hottest?"

# Interactive mode (empty line to quit)
minirag query
```

Example output:

```
Venus is the hottest planet in the solar system. [1] ...

Sources:
  [1] The Inner Planets (inner_planets.md#1, score 1.82)
```

`python -m minirag ...` works the same way. Use `--index PATH` to choose where
the index is stored (default `.minirag/index.json`), and `--chunk-size`,
`--overlap` and `--top-k` to tune ingestion and retrieval.

From Python:

```python
from minirag.pipeline import RAGPipeline

rag = RAGPipeline.from_directory("data/sample_docs")
print(rag.ask("Why is Mars red?").format())
```

## Tests

```bash
python -m pytest
```
