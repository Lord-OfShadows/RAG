"""Command-line interface.

    python -m minirag ingest data/sample_docs --index .minirag/index.json
    python -m minirag ingest data/sample_docs --retriever dense   # embeddings
    python -m minirag query "Which planet is the hottest?" --index .minirag/index.json
    python -m minirag query --index .minirag/index.json        # interactive
    python -m minirag query "..." --generator claude           # answer with Claude
    python -m minirag eval data/eval/questions.json --index .minirag/index.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .evaluation import evaluate, load_eval_set
from .generator import GENERATOR_CHOICES, make_generator
from .llm import DEFAULT_MODEL
from .pipeline import RAGPipeline
from .retrieval import RETRIEVER_CHOICES, make_retriever

DEFAULT_INDEX = Path(".minirag") / "index.json"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="minirag", description="A tiny RAG toolkit.")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Index a directory of .txt/.md files.")
    ingest.add_argument("directory", type=Path)
    ingest.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ingest.add_argument("--chunk-size", type=int, default=500)
    ingest.add_argument("--overlap", type=int, default=100)
    ingest.add_argument(
        "--retriever",
        choices=RETRIEVER_CHOICES,
        default="bm25",
        help="bm25 (keyword) or dense (embeddings). Default: bm25.",
    )

    query = sub.add_parser("query", help="Ask a question against an index.")
    query.add_argument("question", nargs="?", help="Omit for interactive mode.")
    query.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    query.add_argument("--top-k", type=int, default=3)
    query.add_argument(
        "--generator",
        choices=GENERATOR_CHOICES,
        default="auto",
        help="auto uses Claude when ANTHROPIC_API_KEY is set (default: auto).",
    )
    query.add_argument("--model", default=DEFAULT_MODEL, help="Claude model ID.")

    ev = sub.add_parser("eval", help="Measure retrieval recall@k and MRR.")
    ev.add_argument("eval_set", type=Path, help="JSON list of {question, relevant}.")
    ev.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ev.add_argument("--top-k", type=int, default=3)
    return parser


def _cmd_ingest(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(index=make_retriever(args.retriever))
    count = pipeline.ingest(args.directory, chunk_size=args.chunk_size, overlap=args.overlap)
    pipeline.save(args.index)
    print(f"Indexed {count} chunks ({args.retriever}) from {args.directory} -> {args.index}")
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    if not args.index.exists():
        print(f"Index not found: {args.index}. Run 'minirag ingest' first.", file=sys.stderr)
        return 1
    generator = make_generator(args.generator, model=args.model)
    pipeline = RAGPipeline.from_index_file(args.index, top_k=args.top_k, generator=generator)

    if args.question:
        print(pipeline.ask(args.question).format())
        return 0

    print("Ask a question (empty line to quit).")
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            break
        if not question:
            break
        print(pipeline.ask(question).format())
        print()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if not args.index.exists():
        print(f"Index not found: {args.index}. Run 'minirag ingest' first.", file=sys.stderr)
        return 1
    pipeline = RAGPipeline.from_index_file(args.index)
    print(evaluate(pipeline.index, load_eval_set(args.eval_set), k=args.top_k).format())
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "ingest":
            return _cmd_ingest(args)
        if args.command == "eval":
            return _cmd_eval(args)
        return _cmd_query(args)
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
