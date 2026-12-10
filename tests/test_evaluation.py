from pathlib import Path

import pytest

from minirag.bm25 import BM25Index
from minirag.chunking import chunk_documents
from minirag.documents import load_directory
from minirag.evaluation import EvalItem, evaluate, first_relevant_rank, load_eval_set

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = ROOT / "data" / "sample_docs"
EVAL_SET = ROOT / "data" / "eval" / "questions.json"


@pytest.fixture(scope="module")
def index():
    idx = BM25Index()
    idx.add(chunk_documents(load_directory(SAMPLE_DOCS), 300, 60))
    return idx


def test_first_relevant_rank():
    assert first_relevant_rank(["a", "b", "c"], {"b"}) == 2
    assert first_relevant_rank(["a"], {"z"}) is None


def test_sample_eval_set_loads_and_matches_corpus(index):
    items = load_eval_set(EVAL_SET)
    doc_ids = {p.name for p in SAMPLE_DOCS.iterdir()}
    assert items and all(item.relevant <= doc_ids for item in items)


def test_bm25_scores_well_on_sample_set(index):
    report = evaluate(index, load_eval_set(EVAL_SET), k=3)
    assert report.recall_at_k >= 0.9
    assert 0 < report.mrr <= 1


def test_metrics_on_hand_built_items(index):
    items = [
        EvalItem("Which planet is the hottest?", {"inner_planets.md"}),
        EvalItem("Which planet is the hottest?", {"no_such_doc.md"}),
    ]
    report = evaluate(index, items, k=3)
    assert report.recall_at_k == 0.5
    assert report.misses == ["Which planet is the hottest?"]
    assert "recall@3: 0.500" in report.format()


def test_invalid_arguments(index):
    with pytest.raises(ValueError):
        evaluate(index, [], k=3)
    with pytest.raises(ValueError):
        evaluate(index, [EvalItem("q", {"a"})], k=0)
