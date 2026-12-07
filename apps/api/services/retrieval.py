"""
RAG retrieval service — the core retrieval pipeline.

Flow:
  1. Embed the query with Pinecone Inference and search the vector index
  2. Merge in whole-word keyword matches (hybrid retrieval), so a section the
     keywords clearly point at is never lost to a vector miss
  3. If Pinecone is not configured, slow or failing, use keywords alone
  4. Return structured RetrievedLaw results

Matches PRD §3.2, §3.3, §9.3 (fallback chain).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from apps.api.services.cache import CacheService
from apps.api.services.embeddings import EmbeddingService, get_embedding_service
from apps.api.services.fallback_store import keyword_search_scored
from apps.api.services.law_catalog import LawRecord, all_laws, mentions_any
from apps.api.services.pinecone_client import PineconeClient

logger = logging.getLogger("nyayalens.retrieval")

# Score given to a section the user named explicitly ("IPC 420") but that
# neither retriever ranked.
EXPLICIT_REFERENCE_SCORE = 0.6

# Keyword matches added to the vector results in hybrid mode, and the cap on
# how many sections go into the prompt in total.
HYBRID_KEYWORD_EXTRA = 3

# Vector matches below either bar are dropped as noise: an absolute floor, and a
# share of the best match's score (cosine similarity, llama-text-embed-v2).
MIN_VECTOR_SCORE = 0.15
RELATIVE_VECTOR_SCORE = 0.6


@dataclass
class RetrievedLaw:
    """Single retrieved law from vector store or fallback."""

    section_id: str = ""
    act: str = ""
    section_number: str = ""
    title: str = ""
    full_text: str = ""
    simplified: str = ""
    domain: str = ""
    max_punishment: str = ""
    bailable: bool = False
    cognizable: bool = False
    score: float = 0.0
    replaces: str = ""
    in_force: bool = True
    change_note: str = ""

    @property
    def label(self) -> str:
        return f"{self.act} {self.section_number}"

    @classmethod
    def from_record(cls, law: LawRecord, score: float) -> RetrievedLaw:
        return cls(
            section_id=law.section_id,
            act=law.act,
            section_number=law.section_number,
            title=law.title,
            full_text=law.full_text,
            simplified=law.simplified,
            domain=law.domain,
            max_punishment=law.max_punishment,
            bailable=law.bailable,
            cognizable=law.cognizable,
            score=score,
            replaces=law.replaces,
            in_force=law.in_force,
            change_note=law.change_note,
        )


class RetrievalService:
    """
    Orchestrates the full retrieval pipeline:
      Pinecone (primary) → Keyword fallback (secondary)
    With Redis caching and latency tracking.
    """

    def __init__(
        self,
        pinecone_client: PineconeClient,
        embedding_service: EmbeddingService | None = None,
        cache_service: CacheService | None = None,
        pinecone_timeout: float = 5.0,
    ):
        self._pinecone = pinecone_client
        self._embeddings = embedding_service or get_embedding_service()
        self._cache = cache_service
        self._timeout = pinecone_timeout

    async def retrieve(
        self,
        query: str,
        domains: list[str] | None = None,
        top_k: int = 5,
        must_include: list[str] | None = None,
    ) -> tuple[list[RetrievedLaw], dict[str, Any]]:
        """
        Full retrieval pipeline with fallback chain.

        Args:
            query: Case narrative text.
            domains: Detected legal domains for filtering.
            top_k: Number of results to retrieve.
            must_include: Section ids the user referred to explicitly; they are
                added to the results even if neither retriever ranked them.

        Returns:
            Tuple of (results, metadata) where metadata includes latency
            and source info.
        """
        start = time.perf_counter()
        metadata: dict[str, Any] = {
            "source": "none",
            "latency_ms": 0,
            "count": 0,
            "fallback_used": False,
        }

        # --- Attempt 1: hybrid (Pinecone vectors + keywords) ---
        if self._pinecone.is_available:
            try:
                vector_results = await asyncio.wait_for(
                    self._pinecone_search(query, top_k),
                    timeout=self._timeout,
                )
                if vector_results:
                    keyword_hits = keyword_search_scored(query, domains=domains, top_k=top_k)
                    results = self._merge(vector_results, keyword_hits, top_k)
                    results = self._with_explicit(results, must_include)
                    metadata["source"] = "hybrid"
                    metadata["vector_count"] = len(vector_results)
                    metadata["count"] = len(results)
                    metadata["latency_ms"] = int((time.perf_counter() - start) * 1000)
                    logger.info(
                        "Hybrid retrieval: %d results (%d from vectors) in %dms",
                        len(results),
                        len(vector_results),
                        metadata["latency_ms"],
                    )
                    return results, metadata
            except TimeoutError:
                logger.warning(
                    "Pinecone timeout after %.1fs — falling back to keywords",
                    self._timeout,
                )
            except Exception as e:
                logger.error("Pinecone search failed: %s — falling back", e)

        # --- Attempt 2: In-memory keyword fallback ---
        logger.info("Using keyword fallback for retrieval")
        scored = keyword_search_scored(query, domains=domains, top_k=top_k)
        results = [RetrievedLaw.from_record(law, score) for law, score in scored]
        results = self._with_explicit(results, must_include)

        metadata["source"] = "keyword_fallback"
        metadata["count"] = len(results)
        metadata["fallback_used"] = True
        metadata["latency_ms"] = int((time.perf_counter() - start) * 1000)

        logger.info(
            "Keyword fallback: %d results in %dms",
            len(results),
            metadata["latency_ms"],
        )
        return results, metadata

    async def _pinecone_search(self, query: str, top_k: int) -> list[RetrievedLaw]:
        """
        Embed query → search Pinecone → parse results.

        No domain filter: the domains come from keyword detection, and filtering
        on them would hide exactly the semantic matches the vector search is for
        ("took my phone and ran" has no theft keyword).
        """
        query_vector = await self._embeddings.encode_query(query)

        matches = await self._pinecone.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
        )

        # 4. Parse results. Sections the bundled catalog knows are rebuilt from
        # it, so an index embedded from an older laws.json still returns the
        # current text, punishment and IPC mapping.
        catalog = all_laws()
        results = []
        for match in matches:
            meta = match.get("metadata", {})
            section_id = meta.get("section_id", match["id"])
            if section_id in catalog:
                law = catalog[section_id]
                # Same rule as the keyword path: death-only sections need a death.
                if law.requires_any and not mentions_any(query, law.requires_any):
                    continue
                results.append(RetrievedLaw.from_record(law, match.get("score", 0.0)))
                continue
            results.append(
                RetrievedLaw(
                    section_id=meta.get("section_id", match["id"]),
                    act=meta.get("act", ""),
                    section_number=meta.get("section_number", ""),
                    title=meta.get("title", ""),
                    full_text=meta.get("full_text", ""),
                    simplified=meta.get("simplified", ""),
                    domain=meta.get("domain", ""),
                    max_punishment=meta.get("max_punishment", ""),
                    bailable=meta.get("bailable", False),
                    cognizable=meta.get("cognizable", False),
                    score=match.get("score", 0.0),
                )
            )

        return self._drop_weak(results)

    @staticmethod
    def _drop_weak(results: list[RetrievedLaw]) -> list[RetrievedLaw]:
        """Keep vector matches that clear both MIN_VECTOR_SCORE and
        RELATIVE_VECTOR_SCORE times the best match."""
        if not results:
            return results
        best = max(r.score for r in results)
        bar = max(MIN_VECTOR_SCORE, best * RELATIVE_VECTOR_SCORE)
        return [r for r in results if r.score >= bar]

    @staticmethod
    def _merge(
        vector_results: list[RetrievedLaw],
        keyword_hits: list[tuple[LawRecord, float]],
        top_k: int,
    ) -> list[RetrievedLaw]:
        """Every vector result, plus up to HYBRID_KEYWORD_EXTRA keyword-only matches.

        Vector similarity and keyword scores are on different scales, so the
        lists are not cut by score: all vector results stay, and the strongest
        keyword matches the vectors missed are added. A section found both ways
        keeps the higher score. The result is ordered best score first.
        """
        merged = {r.section_id: r for r in vector_results[:top_k]}
        added = 0
        for law, score in keyword_hits:
            existing = merged.get(law.section_id)
            if existing is not None:
                existing.score = max(existing.score, score)
            elif added < HYBRID_KEYWORD_EXTRA:
                merged[law.section_id] = RetrievedLaw.from_record(law, score)
                added += 1
        return sorted(merged.values(), key=lambda r: r.score, reverse=True)

    @staticmethod
    def _with_explicit(
        results: list[RetrievedLaw], must_include: list[str] | None
    ) -> list[RetrievedLaw]:
        """Append explicitly referenced sections that are missing from results."""
        if not must_include:
            return results
        catalog = all_laws()
        present = {r.section_id for r in results}
        for section_id in must_include:
            if section_id in catalog and section_id not in present:
                results.append(
                    RetrievedLaw.from_record(catalog[section_id], EXPLICIT_REFERENCE_SCORE)
                )
                present.add(section_id)
        return results


async def retrieve_laws(
    query: str,
    domains: list[str] | None = None,
    top_k: int = 5,
    must_include: list[str] | None = None,
    pinecone_index: Any | None = None,
    redis_client: Any | None = None,
    pinecone_timeout: float = 5.0,
    cache_ttl: int = 3600,
) -> tuple[list[RetrievedLaw], dict[str, Any]]:
    """
    Convenience function — creates service and runs retrieval.
    Used by the API endpoints.
    """
    pinecone_client = PineconeClient(pinecone_index)
    cache_service = CacheService(redis_client, ttl_seconds=cache_ttl)
    embedding_service = get_embedding_service()

    service = RetrievalService(
        pinecone_client=pinecone_client,
        embedding_service=embedding_service,
        cache_service=cache_service,
        pinecone_timeout=pinecone_timeout,
    )

    return await service.retrieve(query, domains=domains, top_k=top_k, must_include=must_include)


async def vector_laws(
    query: str,
    pinecone_index: Any | None,
    top_k: int = 5,
    timeout: float = 3.0,
) -> list[RetrievedLaw]:
    """Vector matches only, best first; [] when Pinecone is off, slow or failing.

    Used by the live "Likely sections" badges, where a missing result is fine
    but a slow one is not.
    """
    if pinecone_index is None:
        return []
    service = RetrievalService(PineconeClient(pinecone_index), pinecone_timeout=timeout)
    try:
        return await asyncio.wait_for(service._pinecone_search(query, top_k), timeout=timeout)
    except Exception as e:
        logger.warning("Live vector search skipped: %s", e)
        return []
