from minirag.bm25 import SearchResult
from minirag.documents import Chunk
from minirag.prompts import SYSTEM_PROMPT, build_user_prompt, format_context


def _results():
    return [
        SearchResult(Chunk("a#0", "a", "Mars is red.", {"title": "Mars"}), 2.0),
        SearchResult(Chunk("b#0", "b", "Venus is hot.", {}), 1.0),
    ]


def test_context_is_numbered_with_titles():
    assert format_context(_results()) == "[1] Mars\nMars is red.\n\n[2] b\nVenus is hot."


def test_user_prompt_puts_context_before_question():
    prompt = build_user_prompt("Which planet is hot?", _results())
    assert prompt.index("<context>") < prompt.index("Question: Which planet is hot?")


def test_system_prompt_requires_grounding_and_citations():
    assert "only" in SYSTEM_PROMPT and "[1]" in SYSTEM_PROMPT
