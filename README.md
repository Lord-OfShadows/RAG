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
| `generator.py` | `Generator` protocol, extractive generator, `make_generator` |
| `prompts.py` | Prompt template that grounds LLM answers in retrieved chunks |
| `llm.py` | `ClaudeGenerator`: answers with the Claude API (optional) |
| `evaluation.py` | Retrieval metrics (recall@k, MRR) over an eval set |
| `pipeline.py` | `RAGPipeline`: ingest, retrieve, ask |
| `cli.py` | `minirag ingest` / `minirag query` / `minirag eval` |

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

## Answering with Claude (optional)

Install the extra and provide credentials, either by signing in with
`ant auth login` or by setting `ANTHROPIC_API_KEY`:

```bash
pip install -e ".[claude]"
export ANTHROPIC_API_KEY=...   # Windows PowerShell: $env:ANTHROPIC_API_KEY="..."
```

`minirag query` picks its generator with `--generator`:

- `auto` (default): Claude when `ANTHROPIC_API_KEY` is set and `anthropic` is
  installed, otherwise the extractive generator.
- `extractive`: always the offline extractive generator.
- `claude`: always Claude (works with an `ant auth login` profile too).

`--model` chooses the Claude model (default `claude-opus-5-5`). Claude is told
to answer only from the retrieved passages and to cite them as `[n]`.

```python
from minirag.llm import ClaudeGenerator
from minirag.pipeline import RAGPipeline

rag = RAGPipeline.from_directory("data/sample_docs", generator=ClaudeGenerator())
print(rag.ask("Why is Mars red?").format())
```

## Evaluating retrieval

`data/eval/questions.json` lists sample questions with the documents that
answer them. Score the index against it:

```bash
minirag eval data/eval/questions.json --top-k 3
```

This prints recall@k (share of questions with a relevant document in the top
k) and MRR (mean reciprocal rank of the first relevant document).

## Tests

```bash
python -m pytest
```
