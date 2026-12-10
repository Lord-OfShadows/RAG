"""Claude-backed answer generation.

Requires the optional ``anthropic`` package (``pip install minirag[claude]``)
and credentials (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile).
"""

from __future__ import annotations

from typing import Any

from .bm25 import SearchResult
from .generator import NO_ANSWER, Answer
from .prompts import SYSTEM_PROMPT, build_user_prompt

DEFAULT_MODEL = "claude-opus-5-5"
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeGenerator:
    """Generates grounded, cited answers with the Claude API."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16000,
        effort: str = "low",
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise RuntimeError(
                    "ClaudeGenerator needs the 'anthropic' package: "
                    "pip install 'minirag[claude]'"
                ) from exc
            self._client = anthropic.Anthropic()
        return self._client

    def generate(self, query: str, results: list[SearchResult]) -> Answer:
        if not results:
            return Answer(NO_ANSWER, [])

        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            betas=[_FALLBACK_BETA],
            fallbacks="default",
            messages=[{"role": "user", "content": build_user_prompt(query, results)}],
        )

        if response.stop_reason == "refusal":
            return Answer(NO_ANSWER, results)
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        return Answer(text or NO_ANSWER, results)
