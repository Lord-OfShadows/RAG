import json

import pytest

from minirag.bm25 import BM25Index
from minirag.documents import Chunk


@pytest.fixture
def index():
    idx = BM25Index()
    idx.add(
        [
            Chunk("a#0", "a", "Mars is the red planet with two small moons."),
            Chunk("b#0", "b", "Jupiter is a gas giant and the largest planet."),
            Chunk("c#0", "c", "Bread is baked from flour, water and yeast."),
        ]
    )
    return idx


def test_len_counts_chunks(index):
    assert len(index) == 3


def test_search_ranks_relevant_chunk_first(index):
    results = index.search("Which planet is red?")
    assert results[0].chunk.chunk_id == "a#0"
    assert results[0].score > 0


def test_search_excludes_non_matching_chunks(index):
    ids = [r.chunk.chunk_id for r in index.search("largest gas planet")]
    assert ids[0] == "b#0"
    assert "c#0" not in ids


def test_search_respects_top_k(index):
    assert len(index.search("planet", top_k=1)) == 1


def test_search_with_no_useful_terms_returns_empty(index):
    assert index.search("the of and") == []
    assert index.search("submarine") == []


def test_empty_index_returns_empty():
    assert BM25Index().search("anything") == []


def test_rare_terms_have_higher_idf(index):
    assert index.idf("yeast") > index.idf("planet")


def test_save_and_load_round_trip(index, tmp_path):
    path = tmp_path / "nested" / "idx.json"
    index.save(path)
    loaded = BM25Index.load(path)
    assert len(loaded) == len(index)
    assert [r.chunk.chunk_id for r in loaded.search("red planet")] == [
        r.chunk.chunk_id for r in index.search("red planet")
    ]


def test_load_rejects_unknown_version(index, tmp_path):
    path = tmp_path / "idx.json"
    data = index.to_dict()
    data["version"] = 999
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        BM25Index.load(path)
