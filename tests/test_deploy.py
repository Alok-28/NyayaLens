"""Behaviour that matters once the app runs behind the Next.js proxy on a host."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from apps.api.config import Settings, get_settings
from apps.api.main import app
from apps.api.routers import analyze
from apps.api.routers.analyze import _client_ip
from apps.api.routers.cases import MOCK_DB, _BoundedCaseStore
from apps.api.services.cache import CacheService
from tests.conftest import HIT_AND_RUN, llm_analysis

client = TestClient(app)


def _request(headers: dict[str, str], host: str = "10.0.0.1") -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/analyze-case",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "client": (host, 1234),
        }
    )


def _settings(**overrides: Any) -> Settings:
    return get_settings().model_copy(update=overrides)


# ── Client address behind the proxy ─────────


def test_forwarded_ip_is_trusted_with_the_proxy_secret() -> None:
    settings = _settings(proxy_secret="s3cret")
    req = _request({"X-Proxy-Secret": "s3cret", "X-Client-IP": "203.0.113.7"})
    assert _client_ip(req, settings) == "203.0.113.7"


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Client-IP": "203.0.113.7"},
        {"X-Proxy-Secret": "wrong", "X-Client-IP": "203.0.113.7"},
        {"X-Proxy-Secret": "s3cret"},
    ],
)
def test_forwarded_ip_is_ignored_without_a_valid_secret(headers: dict[str, str]) -> None:
    settings = _settings(proxy_secret="s3cret")
    assert _client_ip(_request(headers), settings) == "10.0.0.1"


def test_forwarded_ip_is_ignored_when_no_secret_is_configured() -> None:
    settings = _settings(proxy_secret="")
    req = _request({"X-Proxy-Secret": "", "X-Client-IP": "203.0.113.7"})
    assert _client_ip(req, settings) == "10.0.0.1"


# ── Database URLs from hosted providers ─────


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("", ""),
        ("postgres://u:p@h/db", "postgresql+asyncpg://u:p@h/db"),
        (
            "postgresql://u:p@ep-x.neon.tech/db?sslmode=require&channel_binding=require",
            "postgresql+asyncpg://u:p@ep-x.neon.tech/db?ssl=require",
        ),
        (
            "postgresql+asyncpg://u:p@h/db?application_name=nl",
            "postgresql+asyncpg://u:p@h/db?application_name=nl",
        ),
    ],
)
def test_async_database_url_suits_asyncpg(given: str, expected: str) -> None:
    assert _settings(database_url=given).async_database_url == expected


# ── In-memory case store ────────────────────


def test_memory_store_drops_the_oldest_cases() -> None:
    store = _BoundedCaseStore(max_items=2)
    for key in ("a", "b", "c"):
        store[key] = None  # type: ignore[assignment]
    assert list(store) == ["b", "c"]


def test_cached_analysis_still_gets_a_loadable_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Redis hit used to return a case id that was never stored (results page 404)."""

    async def cached(self: CacheService, case_text: str, location: str = "") -> dict[str, Any]:
        return llm_analysis(laws=[])

    monkeypatch.setattr(CacheService, "get", cached)

    res = client.post("/analyze-case", json={"case_text": HIT_AND_RUN, "location": "Pune"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["from_cache"] is True

    case = client.get(f"/cases/{body['case_id']}")
    assert case.status_code == 200, case.text
    assert case.json()["input_text"] == HIT_AND_RUN


def test_case_stays_loadable_when_the_database_write_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a database connected but failing, the case falls back to memory."""

    class BrokenSession:
        async def __aenter__(self) -> None:
            raise ConnectionError("database went away")

        async def __aexit__(self, *exc: object) -> None:
            return None

    async def cached(self: CacheService, case_text: str, location: str = "") -> dict[str, Any]:
        return llm_analysis(laws=[])

    from apps.api.db import base

    monkeypatch.setattr(CacheService, "get", cached)
    monkeypatch.setattr(base, "async_session_factory", BrokenSession)
    monkeypatch.setattr(app.state, "db_engine", object(), raising=False)

    res = client.post("/analyze-case", json={"case_text": HIT_AND_RUN, "location": "Pune"})
    assert res.status_code == 200, res.text
    case_id = res.json()["case_id"]
    assert case_id in MOCK_DB

    case = client.get(f"/cases/{case_id}")
    assert case.status_code == 200, case.text


def test_rate_limit_applies_per_forwarded_visitor(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api.services import rate_limit

    monkeypatch.setattr(get_settings(), "rate_limit_per_hour", 1)
    monkeypatch.setattr(get_settings(), "proxy_secret", "s3cret")
    monkeypatch.setattr(rate_limit, "_memory_limiters", {})

    async def cached(self: CacheService, case_text: str, location: str = "") -> dict[str, Any]:
        return llm_analysis(laws=[])

    monkeypatch.setattr(CacheService, "get", cached)

    def post(ip: str) -> int:
        return client.post(
            "/analyze-case",
            json={"case_text": HIT_AND_RUN, "location": "Pune"},
            headers={"X-Proxy-Secret": "s3cret", "X-Client-IP": ip},
        ).status_code

    assert post("198.51.100.1") == 200
    assert post("198.51.100.1") == 429
    # A different visitor behind the same proxy is not affected.
    assert post("198.51.100.2") == 200


def test_analyze_module_has_no_per_request_key_override() -> None:
    """Visitors must not be able to swap the server's Groq key."""
    from apps.api.models.schemas import CaseRequest, RefineRequest
    from apps.api.services.llm_client import LLMClient

    assert "groq_api_key" not in CaseRequest.model_fields
    assert "groq_api_key" not in RefineRequest.model_fields
    assert not hasattr(LLMClient, "set_api_key")
    assert analyze  # module imports cleanly
