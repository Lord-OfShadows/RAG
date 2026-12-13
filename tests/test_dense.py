import json
from pathlib import Path

import pytest

from minirag.chunking import chunk_documents
from minirag.dense import DenseIndex, HashingEmbedder, cosine, make_embedder
from minirag.documents import Chunk, load_directory
from minirag.evaluation import evaluate, load_eval_set

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def index():
    idx = DenseIndex()
    idx.add(
        [
            Chunk("a#0", "a", "Mars is the red planet with two small moons."),
            Chunk("b#0", "b", "Jupiter is a gas giant and the largest planet."),
            Chunk("c#0", "c", "Bread is baked from flour, water and yeast."),
        ]
    )
    return idx


def test_embeddings_are_stable_and_normalized():
    embedder = HashingEmbedder(dim=64)
    first, again = embedder.embed(["Red planet"]), HashingEmbedder(dim=64).embed(["Red planet"])
    assert first == again
    assert len(first[0]) == 64
    assert sum(x * x for x in first[0]) == pytest.approx(1.0)


def test_empty_text_embeds_to_zero_vector():
    assert HashingEmbedder(dim=8).embed([""]) == [[0.0] * 8]


def test_word_pieces_make_related_words_similar():
    embedder = HashingEmbedder()
    planet, planetary, bread = embedder.embed(["planet", "planetary", "bread"])
    assert cosine(planet, planetary) > cosine(planet, bread)


def test_invalid_embedder_settings_rejected():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)
    with pytest.raises(ValueError):
        make_embedder("nope")


def test_search_ranks_relevant_chunk_first(index):
    results = index.search("Which planet is red?")
    assert results[0].chunk.chunk_id == "a#0"
    assert results[0].score > 0


def test_search_drops_unrelated_chunks(index):
    assert "c#0" not in [r.chunk.chunk_id for r in index.search("largest gas planet")]
    assert index.search("submarine") == []
    assert index.search("   ") == []


def test_search_respects_top_k(index):
    assert len(index.search("planet", top_k=1)) == 1


def test_empty_index_returns_empty():
    assert DenseIndex().search("anything") == []


def test_save_and_load_round_trip(index, tmp_path):
    path = tmp_path / "nested" / "dense.json"
    index.save(path)
    loaded = DenseIndex.load(path)
    assert len(loaded) == len(index)
    assert loaded.embedder.config() == index.embedder.config()
    got = [(r.chunk.chunk_id, round(r.score, 4)) for r in loaded.search("red planet")]
    assert got == [(r.chunk.chunk_id, round(r.score, 4)) for r in index.search("red planet")]


def test_load_rejects_bad_files(index, tmp_path):
    path = tmp_path / "dense.json"
    data = index.to_dict()
    data["version"] = 999
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        DenseIndex.load(path)
    data = index.to_dict()
    data["vectors"].pop()
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        DenseIndex.load(path)


def test_custom_embedder_can_be_plugged_in(tmp_path):
    class KeywordEmbedder:
        name = "keyword"
        dim = 2

        def config(self):
            return {}

        def embed(self, texts):
            return [[float("mars" in t.lower()), float("bread" in t.lower())] for t in texts]

    idx = DenseIndex(embedder=KeywordEmbedder())
    idx.add([Chunk("a#0", "a", "Mars facts"), Chunk("c#0", "c", "Bread facts")])
    assert [r.chunk.chunk_id for r in idx.search("about mars")] == ["a#0"]

    path = tmp_path / "custom.json"
    idx.save(path)
    with pytest.raises(ValueError):
        DenseIndex.load(path)  # unregistered embedder needs to be passed in
    assert len(DenseIndex.load(path, embedder=KeywordEmbedder())) == 2


def test_dense_retrieval_on_sample_eval_set():
    idx = DenseIndex()
    idx.add(chunk_documents(load_directory(ROOT / "data" / "sample_docs"), 300, 60))
    report = evaluate(idx, load_eval_set(ROOT / "data" / "eval" / "questions.json"), k=3)
    assert report.recall_at_k >= 0.9
    assert report.mrr >= 0.8
