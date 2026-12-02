"""LLM provider interface. All model calls go through here — never direct SDK use."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMMessage:
    """A single chat message."""

    role: str
    content: str


@dataclass(frozen=True)
class LLMResult:
    """Completed generation with usage metadata."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class LLMProvider(Protocol):
    """Contract every LLM backend must satisfy (Groq adapter is the only prod one)."""

    @property
    def model_name(self) -> str:
        """Underlying model identifier."""
        ...

    def complete(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> LLMResult:
        """Generate a completion for the given conversation.

        Raises:
            RuntimeError: If the backend call fails.
        """
        ...


__all__ = ["LLMMessage", "LLMResult", "LLMProvider"]
