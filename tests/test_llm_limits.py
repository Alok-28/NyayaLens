"""Groq usage limits: a clear 503 instead of a half-empty analysis, and no caching of failures."""

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from groq import RateLimitError

from apps.api.main import app
from apps.api.services.cache import CacheService
from apps.api.services.llm_client import LLMClient, LLMRateLimitedError, _rate_limit_wait
from tests.conftest import HIT_AND_RUN

client = TestClient(app)


def groq_429(retry_after: str = "12") -> RateLimitError:
    response = httpx.Response(
        429,
        headers={"retry-after": retry_after},
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )
    return RateLimitError("Rate limit reached", response=response, body=None)


@pytest.fixture
def cache_writes(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    writes: list[Any] = []

    async def no_hit(self: CacheService, *args: Any) -> None:
        return None

    async def record(self: CacheService, *args: Any) -> None:
        writes.append(args)

    monkeypatch.setattr(CacheService, "get", no_hit)
    monkeypatch.setattr(CacheService, "set", record)
    return writes


def test_retry_after_is_read_from_groq_headers() -> None:
    assert _rate_limit_wait(groq_429("7.2")) == 8
    assert _rate_limit_wait(groq_429("soon")) == 60
    assert _rate_limit_wait(ValueError("other")) is None


async def test_both_models_rate_limited_raises_a_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits = iter(["30", "9"])

    async def limited(self: LLMClient, **kwargs: Any) -> dict[str, Any]:
        raise groq_429(next(waits))

    monkeypatch.setattr(LLMClient, "generate", limited)
    with pytest.raises(LLMRateLimitedError) as info:
        await LLMClient().generate_with_fallback("prompt")
    assert info.value.retry_after == 9  # the sooner of the two models


def test_analyze_returns_503_with_retry_after_when_groq_is_busy(
    monkeypatch: pytest.MonkeyPatch, cache_writes: list[Any]
) -> None:
    async def limited(self: LLMClient, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise LLMRateLimitedError(12)

    monkeypatch.setattr(LLMClient, "generate_with_fallback", limited)
    res = client.post("/analyze-case", json={"case_text": HIT_AND_RUN, "location": "Pune"})
    assert res.status_code == 503
    assert res.headers["Retry-After"] == "12"
    detail = res.json()["detail"]
    assert detail["error"] == "RATE_LIMITED"
    assert "12 seconds" in detail["message"]
    assert cache_writes == []


def test_partial_analysis_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, cache_writes: list[Any]
) -> None:
    async def broken(self: LLMClient, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Both models failed")

    monkeypatch.setattr(LLMClient, "generate_with_fallback", broken)
    res = client.post("/analyze-case", json={"case_text": HIT_AND_RUN, "location": "Pune"})
    assert res.status_code == 200  # the retrieved sections are still shown
    assert cache_writes == []


def test_reasoning_effort_is_sent_only_to_gpt_oss_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import json
    from types import SimpleNamespace

    sent: list[dict[str, Any]] = []

    async def create(**kwargs: Any) -> Any:
        sent.append(kwargs)
        message = SimpleNamespace(content=json.dumps({"summary": "ok"}))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    llm = LLMClient()
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "_get_client", lambda: fake)

    asyncio.run(llm.generate("p", model_name="openai/gpt-oss-120b"))
    asyncio.run(llm.generate("p", model_name="llama-3.1-8b-instant"))
    assert sent[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in sent[1]
    assert sent[0]["max_tokens"] == 2048
