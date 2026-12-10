from types import SimpleNamespace

from minirag.bm25 import SearchResult
from minirag.documents import Chunk
from minirag.generator import NO_ANSWER
from minirag.llm import DEFAULT_MODEL, ClaudeGenerator


class FakeClient:
    def __init__(self, content, stop_reason="end_turn"):
        self.calls = []
        response = SimpleNamespace(content=content, stop_reason=stop_reason)

        def create(**kwargs):
            self.calls.append(kwargs)
            return response

        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def _text(t):
    return SimpleNamespace(type="text", text=t)


RESULTS = [SearchResult(Chunk("a#0", "a", "Venus is the hottest planet.", {"title": "Venus"}), 1.5)]


def test_generates_answer_from_text_blocks():
    client = FakeClient([SimpleNamespace(type="thinking", thinking=""), _text("Venus [1]")])
    answer = ClaudeGenerator(client=client).generate("Hottest planet?", RESULTS)
    assert answer.text == "Venus [1]"
    assert answer.sources == RESULTS


def test_request_uses_grounded_prompt_and_default_model():
    client = FakeClient([_text("ok")])
    ClaudeGenerator(client=client).generate("Hottest planet?", RESULTS)
    call = client.calls[0]
    assert call["model"] == DEFAULT_MODEL
    assert "Venus is the hottest planet." in call["messages"][0]["content"]
    assert call["fallbacks"] == "default"


def test_no_results_skips_api_call():
    client = FakeClient([_text("unused")])
    answer = ClaudeGenerator(client=client).generate("Anything?", [])
    assert answer.text == NO_ANSWER and client.calls == []


def test_refusal_returns_no_answer():
    client = FakeClient([], stop_reason="refusal")
    assert ClaudeGenerator(client=client).generate("q", RESULTS).text == NO_ANSWER
