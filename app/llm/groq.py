"""Groq chat-completions adapter implementing the LLMProvider contract.

Uses httpx directly against the Groq OpenAI-compatible ``/chat/completions``
endpoint (default ``https://api.groq.com/openai/v1``). Timeouts and failures
surface as RuntimeError so callers map them to typed 503 responses; nothing
is ever silently swallowed.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from .provider import LLMMessage, LLMResult

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"


class GroqProvider:
    """Groq backend implementing :class:`LLMProvider`."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = _DEFAULT_BASE_URL,
        timeout_seconds: float = 60.0,
    ) -> None:
        """Bind credentials, model, and endpoint; no network I/O here.

        Args:
            api_key: Groq API key (``gsk_...``).
            model: Groq model id (e.g. ``openai/gpt-oss-120b``).
            base_url: Groq OpenAI-compatible base URL.
            timeout_seconds: HTTP timeout for completions.

        Raises:
            ValueError: If api_key, model, or base_url is empty.
        """
        if not api_key:
            raise ValueError("api_key must be non-empty")
        if not model:
            raise ValueError("model must be non-empty")
        clean_base = base_url.strip().rstrip("/")
        if not clean_base:
            raise ValueError("base_url must be non-empty")
        self._api_key = api_key
        self._model = model
        self._base_url = clean_base
        self._timeout = timeout_seconds

    @property
    def model_name(self) -> str:
        """Underlying model identifier."""
        return self._model

    def complete(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> LLMResult:
        """Call ``POST {base_url}/chat/completions`` and return the reply.

        Args:
            system: System prompt enforcing grounded answering.
            messages: Conversation messages (user question + context).
            max_tokens: Maximum completion tokens.
            temperature: Sampling temperature (0.0 to 2.0; lower is more deterministic).

        Raises:
            ValueError: If messages is empty.
            RuntimeError: If the HTTP call or response parsing fails.
        """
        if not messages:
            raise ValueError("messages must be non-empty")
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": max(0.0, min(float(temperature), 2.0)),
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
        }
        max_retries = 3
        body: dict[str, Any] = {}
        for attempt in range(max_retries):
            try:
                response = httpx.post(
                    url,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=self._timeout,
                )
                status_code = getattr(response, "status_code", 200)
                if status_code == 429 and attempt < max_retries - 1:
                    headers = getattr(response, "headers", {})
                    retry_after = headers.get("Retry-After") if hasattr(headers, "get") else None
                    raw_delay = (
                        float(retry_after)
                        if retry_after and str(retry_after).isdigit()
                        else (2.0 * (attempt + 1))
                    )
                    # Cap at 10 s: a single rate-limited retry should not
                    # monopolise a worker thread for 25+ s.
                    delay = min(raw_delay, 10.0)
                    logger.warning(
                        "Groq rate limit (429) hit, retrying",
                        extra={"attempt": attempt + 1, "delay": delay},
                    )
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                body = response.json()
                break
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 and attempt < max_retries - 1:
                    # Cap at 10 s for the same reason as above.
                    delay = min(2.0 * (attempt + 1), 10.0)
                    logger.warning(
                        "Groq rate limit (429) hit, retrying",
                        extra={"attempt": attempt + 1, "delay": delay},
                    )
                    time.sleep(delay)
                    continue
                logger.warning("Groq API call failed", exc_info=exc)
                raise RuntimeError(f"Groq API call failed: {exc}") from exc
            except Exception as exc:
                logger.warning("Groq API call failed", exc_info=exc)
                raise RuntimeError(f"Groq API call failed: {exc}") from exc
        try:
            choices = body.get("choices", [])
            if not choices:
                raise ValueError("response contains no choices")
            message = choices[0].get("message", {})
            text = str(message.get("content", "") or "").strip()
            if not text:
                raise ValueError("response contains empty content")
            usage = body.get("usage", {})
            return LLMResult(
                text=text,
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
                model=str(body.get("model", self._model)),
            )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Groq response parsing failed: {exc}") from exc


__all__ = ["GroqProvider", "_DEFAULT_BASE_URL"]
