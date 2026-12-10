from pathlib import Path

import pytest

from minirag.cli import main
from minirag.generator import NO_ANSWER, ExtractiveGenerator
from minirag.pipeline import RAGPipeline

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


@pytest.fixture(scope="module")
def pipeline():
    return RAGPipeline.from_directory(SAMPLE_DOCS, chunk_size=300, overlap=60)


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Which planet is the hottest?", "Venus"),
        ("Why is Mars red?", "iron oxide"),
        ("What is the largest moon in the solar system?", "Ganymede"),
        ("Where do long-period comets come from?", "Oort Cloud"),
        ("Which planet is farthest from the Sun?", "Neptune"),
    ],
)
def test_pipeline_answers_sample_questions(pipeline, question, expected):
    answer = pipeline.ask(question)
    assert expected in answer.text
    assert answer.sources
    assert "[1]" in answer.text


def test_pipeline_reports_when_nothing_matches(pipeline):
    answer = pipeline.ask("How do I bake sourdough bread?")
    assert answer.text == NO_ANSWER
    assert answer.sources == []


def test_top_k_limits_sources():
    pipeline = RAGPipeline.from_directory(SAMPLE_DOCS, top_k=1)
    assert len(pipeline.ask("planet").sources) == 1


def test_generator_respects_max_sentences(pipeline):
    pipeline_one = RAGPipeline(index=pipeline.index, generator=ExtractiveGenerator(1))
    assert pipeline_one.ask("Which planet is the hottest?").text.count("[") == 1


def test_answer_format_lists_sources(pipeline):
    formatted = pipeline.ask("Why is Mars red?").format()
    assert "Sources:" in formatted
    assert "The Inner Planets" in formatted


def test_saved_index_gives_same_answers(pipeline, tmp_path):
    path = tmp_path / "index.json"
    pipeline.save(path)
    reloaded = RAGPipeline.from_index_file(path)
    question = "What are Saturn's rings made of?"
    assert reloaded.ask(question).text == pipeline.ask(question).text


def test_cli_ingest_then_query(tmp_path, capsys):
    index = tmp_path / "idx.json"
    assert main(["ingest", str(SAMPLE_DOCS), "--index", str(index)]) == 0
    assert index.exists()
    question = ["query", "Which planet is the hottest?", "--index", str(index)]
    assert main(question + ["--generator", "extractive"]) == 0
    assert "Venus" in capsys.readouterr().out


def test_cli_query_with_claude_generator(tmp_path, capsys, monkeypatch):
    from minirag.generator import Answer
    from minirag.llm import ClaudeGenerator

    seen = {}

    def fake_generate(self, query, results):
        seen["model"] = self.model
        return Answer("Venus [1]", results)

    monkeypatch.setattr(ClaudeGenerator, "generate", fake_generate)
    index = tmp_path / "idx.json"
    main(["ingest", str(SAMPLE_DOCS), "--index", str(index)])
    args = ["query", "Hottest planet?", "--index", str(index)]
    assert main(args + ["--generator", "claude", "--model", "claude-sonnet-5-5"]) == 0
    assert "Venus [1]" in capsys.readouterr().out
    assert seen["model"] == "claude-sonnet-5-5"


def test_cli_query_without_index_fails(tmp_path, capsys):
    assert main(["query", "anything", "--index", str(tmp_path / "missing.json")]) == 1
    assert "Index not found" in capsys.readouterr().err


def test_cli_ingest_missing_directory_fails(tmp_path, capsys):
    assert main(["ingest", str(tmp_path / "nope"), "--index", str(tmp_path / "i.json")]) == 1
    assert "Error" in capsys.readouterr().err
