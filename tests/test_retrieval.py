from pathlib import Path

import pytest

from minirag.bm25 import BM25Index
from minirag.cli import main
from minirag.dense import DenseIndex
from minirag.documents import Chunk
from minirag.generator import NO_ANSWER
from minirag.pipeline import RAGPipeline
from minirag.retrieval import load_index, make_retriever

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = ROOT / "data" / "sample_docs"


def test_make_retriever():
    assert isinstance(make_retriever("bm25"), BM25Index)
    assert isinstance(make_retriever("dense"), DenseIndex)
    with pytest.raises(ValueError):
        make_retriever("nope")


@pytest.mark.parametrize("kind,cls", [("bm25", BM25Index), ("dense", DenseIndex)])
def test_load_index_detects_type(tmp_path, kind, cls):
    index = make_retriever(kind)
    index.add([Chunk("a#0", "a", "Mars is the red planet.")])
    path = tmp_path / "idx.json"
    index.save(path)
    loaded = load_index(path)
    assert isinstance(loaded, cls)
    assert len(loaded) == 1


def test_pipeline_with_dense_index():
    pipeline = RAGPipeline.from_directory(
        SAMPLE_DOCS, chunk_size=300, overlap=60, index=DenseIndex()
    )
    assert "Venus" in pipeline.ask("Which planet is the hottest?").text
    assert pipeline.ask("How do I bake sourdough bread?").text == NO_ANSWER


def test_cli_dense_ingest_query_and_eval(tmp_path, capsys):
    index = tmp_path / "dense.json"
    assert main(["ingest", str(SAMPLE_DOCS), "--index", str(index), "--retriever", "dense"]) == 0
    assert "(dense)" in capsys.readouterr().out
    assert isinstance(load_index(index), DenseIndex)

    query = ["query", "Why is Mars red?", "--index", str(index), "--generator", "extractive"]
    assert main(query) == 0
    assert "iron oxide" in capsys.readouterr().out

    eval_set = ROOT / "data" / "eval" / "questions.json"
    assert main(["eval", str(eval_set), "--index", str(index)]) == 0
    assert "recall@3" in capsys.readouterr().out


def test_pipeline_keeps_an_empty_index_it_is_given():
    index = DenseIndex()
    assert RAGPipeline(index=index).index is index
