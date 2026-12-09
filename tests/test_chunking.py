import pytest

from minirag.chunking import chunk_document, split_text
from minirag.documents import Document


def test_short_text_is_single_chunk():
    assert split_text("Hello world.", chunk_size=100, overlap=10) == ["Hello world."]


def test_empty_text_has_no_chunks():
    assert split_text("   \n\n  ", chunk_size=100, overlap=10) == []


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Paragraph number {i} has some words in it." for i in range(50))
    chunks = split_text(text, chunk_size=120, overlap=30)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


def test_consecutive_chunks_overlap():
    text = "\n\n".join(f"Sentence {i}." for i in range(40))
    chunks = split_text(text, chunk_size=60, overlap=25)
    for prev, nxt in zip(chunks, chunks[1:]):
        last_piece = "Sentence " + prev.split("Sentence ")[-1]
        assert last_piece in nxt


def test_long_paragraph_is_split_by_sentence_then_words():
    text = "Short one. " + "word " * 100
    chunks = split_text(text, chunk_size=50, overlap=0)
    assert chunks[0].startswith("Short one.")
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks).count("word") == 100


def test_all_content_is_preserved_without_overlap():
    words = [f"w{i}" for i in range(300)]
    chunks = split_text(" ".join(words), chunk_size=80, overlap=0)
    assert " ".join(chunks).split() == words


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", chunk_size=size, overlap=overlap)


def test_chunk_document_sets_ids_and_metadata():
    doc = Document("guide.md", "A.\n\nB.\n\nC.", {"title": "Guide"})
    chunks = chunk_document(doc, chunk_size=3, overlap=0)
    assert [c.chunk_id for c in chunks] == ["guide.md#0", "guide.md#1", "guide.md#2"]
    assert all(c.metadata["title"] == "Guide" for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == [0, 1, 2]
