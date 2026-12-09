import pytest

from minirag.documents import Chunk, load_directory, load_document


def test_load_document_uses_heading_as_title(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# My Notes\n\nSome content.", encoding="utf-8")
    doc = load_document(path, root=tmp_path)
    assert doc.doc_id == "notes.md"
    assert doc.metadata["title"] == "My Notes"
    assert "Some content." in doc.text


def test_load_document_falls_back_to_filename_title(tmp_path):
    path = tmp_path / "plain.txt"
    path.write_text("No heading here.", encoding="utf-8")
    assert load_document(path).metadata["title"] == "plain"


def test_load_document_rejects_unsupported_type(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"\x89PNG")
    with pytest.raises(ValueError):
        load_document(path)


def test_load_directory_is_recursive_and_sorted(tmp_path):
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.md").write_text("a", encoding="utf-8")
    (tmp_path / "skip.csv").write_text("x", encoding="utf-8")
    docs = load_directory(tmp_path)
    assert [d.doc_id for d in docs] == ["b.txt", "sub/a.md"]


def test_load_directory_requires_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        load_directory(tmp_path / "missing")


def test_chunk_round_trips_through_dict():
    chunk = Chunk("d#0", "d", "hello", {"title": "D"})
    assert Chunk.from_dict(chunk.to_dict()) == chunk
