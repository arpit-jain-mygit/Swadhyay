"""Turns retrieved passages plus a question into an answer, using Claude.

The model is told to use ONLY the passages it is given. If the passages do
not contain the answer, it must reply with the fixed phrase NO_ANSWER.
"""

from __future__ import annotations

import os
from typing import Protocol

NO_ANSWER = "I don't know."

SYSTEM_PROMPT = f"""You are a document-only assistant.

Rules you must follow without exception:
1. Answer ONLY using the information inside the <passages> block of the user message.
2. Do not use any knowledge from outside those passages, even if you are sure it is correct.
3. Do not add opinions, interpretations, or examples that are not in the passages.
4. If the passages do not contain the answer, reply with exactly: {NO_ANSWER}
5. Cite the passage numbers you used in square brackets, for example [1] or [2][3].
6. Give the complete answer that the passages support. Do not cut it short, and do not pad it.
7. Cite every passage you used. Do not cite passages you did not use.
"""


class Generator(Protocol):
    def answer(self, question: str, passages: list[str]) -> str: ...


def build_user_message(question: str, passages: list[str]) -> str:
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return f"<passages>\n{numbered}\n</passages>\n\nQuestion: {question}"


class ClaudeGenerator:
    """Calls the Claude Messages API. Needs the ANTHROPIC_API_KEY environment variable."""

    def __init__(self, model: str | None = None, max_tokens: int = 1200) -> None:
        import anthropic  # imported here so tests can run without the SDK configured

        self._client = anthropic.Anthropic()
        self._model = model or os.getenv("RAG_MODEL", "claude-sonnet-5-6")
        self._max_tokens = max_tokens

    def answer(self, question: str, passages: list[str]) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_message(question, passages)}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()
