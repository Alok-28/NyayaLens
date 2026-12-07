"""Hybrid retrieval: Pinecone vector matches merged with keyword matches.

Pinecone and its hosted embeddings are replaced with fakes, so these tests
need no network or API key.
"""

from collections.abc import Iterator
from typing import Any

import pytest

from apps.api.services.pinecone_client import PineconeClient
from apps.api.services.retrieval import (
    HYBRID_KEYWORD_EXTRA,
    MIN_VECTOR_SCORE,
    RetrievalService,
)

SNATCHING = "A guy on a bike grabbed the phone right out of my hand and rode off."


class FakeEmbeddings:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def encode_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.1] * 4


class FakeIndex:
    """Stands in for a pinecone Index; returns fixed matches."""

    def __init__(self, matches: list[tuple[str, float]], fail: bool = False) -> None:
        self._matches = matches
        self._fail = fail
        self.calls: list[dict[str, Any]] = []

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self._fail:
            raise ConnectionError("pinecone is down")
        return {
            "matches": [
                {"id": sid, "score": score, "metadata": {"section_id": sid}}
                for sid, score in self._matches
            ]
        }


def service(index: FakeIndex) -> RetrievalService:
    return RetrievalService(
        pinecone_client=PineconeClient(index),
        embedding_service=FakeEmbeddings(),  # type: ignore[arg-type]
        pinecone_timeout=5.0,
    )


async def test_vector_match_without_keywords_is_retrieved() -> None:
    """The point of the vectors: snatching is found though no keyword says so."""
    index = FakeIndex([("BNS_304", 0.38), ("BNS_303(2)", 0.30)])
    laws, meta = await service(index).retrieve(SNATCHING)
    ids = [law.section_id for law in laws]
    assert meta["source"] == "hybrid"
    assert "BNS_304" in ids
    assert "BNS_303(2)" in ids


async def test_keyword_matches_are_merged_in_and_deduplicated(hit_and_run: str) -> None:
    # The vectors find BNS 281 too; the keywords add the traffic sections they missed.
    index = FakeIndex([("BNS_281", 0.40)])
    laws, _ = await service(index).retrieve(hit_and_run, domains=["traffic_criminal"])
    ids = [law.section_id for law in laws]
    assert ids.count("BNS_281") == 1
    assert len(ids) <= 1 + HYBRID_KEYWORD_EXTRA
    assert len(ids) > 1
    # Best score first.
    assert [law.score for law in laws] == sorted((law.score for law in laws), reverse=True)


async def test_vector_search_is_not_restricted_to_keyword_domains() -> None:
    index = FakeIndex([("BNS_304", 0.38)])
    await service(index).retrieve(SNATCHING, domains=["traffic_criminal"])
    assert not index.calls[0].get("filter")


async def test_weak_vector_matches_are_dropped() -> None:
    index = FakeIndex(
        [
            ("BNS_304", 0.40),
            ("BNS_309(4)", 0.30),  # 75% of the best: kept
            ("MVA_184", 0.20),  # 50% of the best: dropped
            ("BNS_308(2)", MIN_VECTOR_SCORE - 0.01),
        ]
    )
    laws, _ = await service(index).retrieve(SNATCHING)
    ids = {law.section_id for law in laws}
    assert {"BNS_304", "BNS_309(4)"} <= ids
    assert "MVA_184" not in ids
    assert "BNS_308(2)" not in ids


async def test_death_only_sections_need_a_death_in_vector_results() -> None:
    index = FakeIndex([("BNS_304", 0.40), ("BNS_103(1)", 0.39)])
    laws, _ = await service(index).retrieve(SNATCHING)
    assert "BNS_103(1)" not in {law.section_id for law in laws}


async def test_pinecone_failure_falls_back_to_keywords(hit_and_run: str) -> None:
    index = FakeIndex([], fail=True)
    laws, meta = await service(index).retrieve(hit_and_run, domains=["traffic_criminal"])
    assert meta["source"] == "keyword_fallback"
    assert "BNS_281" in {law.section_id for law in laws}


@pytest.mark.parametrize("matches", [[], [("BNS_304", 0.05)]])
async def test_no_usable_vector_results_falls_back_to_keywords(
    hit_and_run: str, matches: list[tuple[str, float]]
) -> None:
    laws, meta = await service(FakeIndex(matches)).retrieve(
        hit_and_run, domains=["traffic_criminal"]
    )
    assert meta["source"] == "keyword_fallback"
    assert laws


def test_embedding_service_batches_and_sets_input_type() -> None:
    from types import SimpleNamespace

    from apps.api.config import get_settings
    from apps.api.services.embeddings import MAX_BATCH, EmbeddingService

    calls: list[dict[str, Any]] = []

    def embed(model: str, inputs: list[str], parameters: dict[str, str]) -> Any:
        calls.append({"model": model, "n": len(inputs), **parameters})
        return SimpleNamespace(data=[SimpleNamespace(values=[1.0, 2.0]) for _ in inputs])

    client = SimpleNamespace(inference=SimpleNamespace(embed=embed))
    embedder = EmbeddingService(get_settings(), client=client)

    vectors = embedder.encode_documents(["text"] * (MAX_BATCH + 4))
    assert len(vectors) == MAX_BATCH + 4
    assert [c["n"] for c in calls] == [MAX_BATCH, 4]
    assert {c["input_type"] for c in calls} == {"passage"}
    assert calls[0]["model"] == get_settings().pinecone_embed_model


# ── Live "Likely sections" badges ───────────

CAR_ON_FOOTPATH = (
    "I hit a man with the car on the footpath but signal was green and he was crossing road"
)


@pytest.fixture
def live_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from fastapi.testclient import TestClient

    from apps.api.main import app
    from apps.api.services import retrieval

    monkeypatch.setattr(retrieval, "get_embedding_service", FakeEmbeddings)
    original = getattr(app.state, "pinecone_index", None)

    def with_index(index: FakeIndex | None) -> TestClient:
        app.state.pinecone_index = index
        return TestClient(app)

    yield with_index
    app.state.pinecone_index = original


def test_live_badges_add_vector_matches_when_no_keyword_matches(live_client: Any) -> None:
    client = live_client(FakeIndex([("BNS_281", 0.27), ("MVA_134", 0.24)]))
    badges = client.post("/detect-jurisdiction", json={"text": CAR_ON_FOOTPATH}).json()["badges"]
    labels = [b["label"] for b in badges]
    assert labels == ["BNS 281", "MVA 134"]
    assert badges[0]["replaces"] == "IPC 279"


def test_live_badges_keep_keyword_matches_first_without_duplicates(
    live_client: Any, hit_and_run: str
) -> None:
    keyword_only = live_client(None).post("/detect-jurisdiction", json={"text": hit_and_run})
    keyword_labels = [b["label"] for b in keyword_only.json()["badges"]]

    client = live_client(FakeIndex([("BNS_281", 0.40), ("MVA_161", 0.35)]))
    labels = [
        b["label"]
        for b in client.post("/detect-jurisdiction", json={"text": hit_and_run}).json()["badges"]
    ]
    assert labels[: len(keyword_labels)] == keyword_labels
    assert len(labels) == len(set(labels)) <= 6


def test_live_badges_survive_a_pinecone_failure(live_client: Any) -> None:
    client = live_client(FakeIndex([], fail=True))
    res = client.post("/detect-jurisdiction", json={"text": CAR_ON_FOOTPATH})
    assert res.status_code == 200
    assert res.json()["badges"] == []


def test_short_text_does_not_query_pinecone(live_client: Any) -> None:
    index = FakeIndex([("BNS_304", 0.4)])
    live_client(index).post("/detect-jurisdiction", json={"text": "my phone was taken"})
    assert index.calls == []
