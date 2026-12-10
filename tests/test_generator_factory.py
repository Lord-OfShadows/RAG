import importlib.util

import pytest

from minirag.generator import ExtractiveGenerator, make_generator
from minirag.llm import ClaudeGenerator


def test_explicit_choices():
    assert isinstance(make_generator("extractive"), ExtractiveGenerator)
    claude = make_generator("claude", model="claude-sonnet-5-5")
    assert isinstance(claude, ClaudeGenerator) and claude.model == "claude-sonnet-5-5"


def test_auto_without_key_is_extractive(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert isinstance(make_generator("auto"), ExtractiveGenerator)


def test_auto_with_key_and_sdk_is_claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert isinstance(make_generator("auto"), ClaudeGenerator)


def test_auto_with_key_but_no_sdk_is_extractive(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert isinstance(make_generator("auto"), ExtractiveGenerator)


def test_unknown_name_rejected():
    with pytest.raises(ValueError):
        make_generator("gpt")
