# MiniRAG: Project Plan

## Goal

Build a small Retrieval-Augmented Generation (RAG) system that:

1. Ingests a folder of `.txt` / `.md` documents.
2. Splits them into overlapping chunks.
3. Builds a searchable index (BM25 or dense embeddings).
4. Answers questions by retrieving the top-k chunks and generating an answer
   that cites its sources.

The core has **no third-party runtime dependencies** (only the Python standard
library), so it runs anywhere with Python 3.10+. A Claude API backend is
available as an optional add-on.

## Directory structure

```
RAG/
├── README.md
├── pyproject.toml            # package metadata, pytest config
├── docs/
│   └── PLAN.md               # this file
├── data/
│   ├── sample_docs/          # small sample corpus for demos and tests
│   └── eval/questions.json   # question -> relevant document eval set
├── src/
│   └── minirag/
│       ├── __init__.py
│       ├── documents.py      # Document / Chunk data models + loader
│       ├── chunking.py       # text splitting with overlap
│       ├── tokenizer.py      # lowercasing, stopwords, tokenization
│       ├── bm25.py           # BM25 index (build, search, save, load)
│       ├── dense.py          # embedders + dense (cosine) index
│       ├── retrieval.py      # Retriever protocol, index factory/loader
│       ├── generator.py      # Generator protocol, extractive generator, factory
│       ├── prompts.py        # grounded prompt template for LLM generators
│       ├── llm.py            # Claude API generator (optional dependency)
│       ├── evaluation.py     # retrieval metrics: recall@k, MRR
│       ├── pipeline.py       # ties ingest -> index -> retrieve -> answer
│       └── cli.py            # `python -m minirag ingest|query`
└── tests/                    # pytest test suite, one file per module
```

## Milestones

### Milestone 0: Scaffolding
- [x] README, .gitignore, git repo
- [x] Plan and directory structure
- [x] `pyproject.toml`, package skeleton, test setup

### Milestone 1: Ingestion
- [x] `Document` and `Chunk` data models
- [x] Loader for `.txt` / `.md` files from a directory
- [x] Chunker: split by paragraphs and pack into size-bounded chunks with overlap
- [x] Unit tests for loading and chunking

### Milestone 2: Retrieval
- [x] Tokenizer with stopword removal
- [x] BM25 index with top-k search
- [x] Save / load the index as JSON
- [x] Unit tests for tokenizer and BM25

### Milestone 3: Question answering + CLI
- [x] Sample document corpus
- [x] Extractive answer generator (picks best sentences, cites sources)
- [x] `RAGPipeline` combining ingest, index, retrieve and generate
- [x] CLI: `ingest` and `query` commands
- [x] End-to-end tests

### Milestone 4: LLM generation
- [x] `Generator` interface with pluggable backends
- [x] Claude API backend (optional dependency, enabled via `ANTHROPIC_API_KEY`)
- [x] Prompt template that grounds answers in the retrieved context

### Milestone 5: Better retrieval (planned)
- [x] Embedding-based dense retrieval
- [ ] Hybrid scoring (BM25 + dense) and re-ranking
- [x] Evaluation script with a small question/answer set (recall@k, MRR)

## How we work

- Each milestone is delivered as a series of small commits directly on `main`.
- Every commit must leave the test suite passing (`python -m pytest`).
- Features are tested with the sample corpus in `data/sample_docs/`.
