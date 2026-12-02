"""Tests for the Groq adapter with stubbed HTTP (no live calls)."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.dependencies import get_llm_provider
from app.llm.groq import GroqProvider
from app.llm.provider import LLMMessage


class _FakeResponse:
    def __init__(self, body: dict[str, Any], *, raise_for_status: bool = False) -> None:
        self._body = body
        self._raise = raise_for_status

    def raise_for_status(self) -> None:
        """Raise like httpx on HTTP errors when configured."""
        if self._raise:
            raise FakeHTTPError("500 server error")

    def json(self) -> dict[str, Any]:
        """Return the preset body."""
        return self._body


class FakeHTTPError(Exception):
    """Stand-in for httpx.HTTPError in failure tests."""


def _ok_body(text: str = "Hello [1].") -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        "model": "openai/gpt-oss-120b",
    }


def test_complete_parses_text_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 200 response yields text, token counts, and model name."""
    import app.llm.groq as groq_module

    seen: dict[str, Any] = {}

    def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        seen["url"] = url
        seen["headers"] = kwargs.get("headers", {})
        assert kwargs["json"]["model"] == "openai/gpt-oss-120b"
        assert kwargs["json"]["messages"][0]["role"] == "system"
        return _FakeResponse(_ok_body())

    monkeypatch.setattr(groq_module.httpx, "post", _fake_post)
    provider = GroqProvider(api_key="gsk-test", model="openai/gpt-oss-120b")
    result = provider.complete(system="sys", messages=[LLMMessage(role="user", content="hi")])
    assert result.text == "Hello [1]."
    assert result.input_tokens == 10
    assert result.output_tokens == 4
    assert result.model == "openai/gpt-oss-120b"
    assert seen["url"].endswith("/chat/completions")
    assert seen["headers"]["Authorization"] == "Bearer gsk-test"


def test_complete_http_failure_raises_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transport errors surface as RuntimeError, never raw httpx errors."""
    import app.llm.groq as groq_module

    def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse({}, raise_for_status=True)

    monkeypatch.setattr(groq_module.httpx, "post", _fake_post)
    provider = GroqProvider(api_key="gsk-test", model="m")
    with pytest.raises(RuntimeError, match="Groq API call failed"):
        provider.complete(system="s", messages=[LLMMessage(role="user", content="q")])


def test_complete_empty_choices_raises_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 200 with no choices is a parsing failure, not an empty answer."""
    import app.llm.groq as groq_module

    monkeypatch.setattr(groq_module.httpx, "post", lambda *a, **k: _FakeResponse({"choices": []}))
    provider = GroqProvider(api_key="gsk-test", model="m")
    with pytest.raises(RuntimeError, match="Groq response parsing failed"):
        provider.complete(system="s", messages=[LLMMessage(role="user", content="q")])


def test_complete_empty_content_raises_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 200 with empty content is a parsing failure, not an empty answer."""
    import app.llm.groq as groq_module

    body = {"choices": [{"message": {"role": "assistant", "content": "  "}}], "usage": {}}
    monkeypatch.setattr(groq_module.httpx, "post", lambda *a, **k: _FakeResponse(body))
    provider = GroqProvider(api_key="gsk-test", model="m")
    with pytest.raises(RuntimeError, match="Groq response parsing failed"):
        provider.complete(system="s", messages=[LLMMessage(role="user", content="q")])


def test_constructor_and_empty_messages_validated() -> None:
    """Empty credentials/model/base_url/messages raise ValueError immediately."""
    with pytest.raises(ValueError):
        GroqProvider(api_key="", model="m")
    with pytest.raises(ValueError):
        GroqProvider(api_key="k", model="")
    with pytest.raises(ValueError):
        GroqProvider(api_key="k", model="m", base_url="  ")
    provider = GroqProvider(api_key="k", model="m")
    assert provider.model_name == "m"
    with pytest.raises(ValueError):
        provider.complete(system="s", messages=[])


def test_get_llm_provider_dispatches_groq() -> None:
    """Factory returns GroqProvider when provider=groq with a key."""
    from pydantic import SecretStr

    from app.core.settings import LLMConfig, Settings

    llm = LLMConfig(
        provider="groq",
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        timeout_seconds=60.0,
        max_tokens=1024,
        api_key=SecretStr("gsk-test"),
    )
    settings = Settings.model_construct(llm=llm)
    provider = get_llm_provider(settings)
    assert isinstance(provider, GroqProvider)
    assert provider.model_name == "openai/gpt-oss-120b"


def test_get_llm_provider_rejects_non_groq() -> None:
    """Factory path no longer accepts claude/openrouter; settings validation rejects them."""
    from pydantic import SecretStr, ValidationError

    from app.core.settings import LLMConfig

    with pytest.raises(ValidationError):
        LLMConfig(
            provider="claude",
            model="m",
            base_url="https://api.groq.com/openai/v1",
            timeout_seconds=60.0,
            max_tokens=1024,
            api_key=SecretStr("k"),
        )
