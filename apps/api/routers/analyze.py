"""
POST /analyze-case — Core analysis endpoint.
Supports both streaming (SSE) and non-streaming responses.

Wires together: Jurisdiction → RAG Retrieval → LLM Reasoning → DB Persistence
Matches PRD §6.1 fully.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import time
import uuid
from collections.abc import AsyncGenerator
from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from apps.api.config import Settings
from apps.api.dependencies import get_current_settings
from apps.api.models.schemas import (
    AnalysisResponse,
    CaseRequest,
    ConsequencesDetail,
    DefenseDetail,
    ErrorCode,
    ErrorDetail,
    ErrorResponse,
    LawDetail,
    ProsecutionDetail,
    RefineRequest,
)
from apps.api.services.cache import CacheService
from apps.api.services.jurisdiction import JurisdictionResult, detect_jurisdiction
from apps.api.services.llm_client import LLMRateLimitedError
from apps.api.services.prompts import applicable_code
from apps.api.services.rate_limit import get_rate_limiter
from apps.api.services.reasoning import run_reasoning
from apps.api.services.retrieval import retrieve_laws

logger = logging.getLogger("nyayalens.api.analyze")

router = APIRouter(tags=["Analysis"])


def _hash_ip(ip: str) -> str:
    """SHA-256 hash of client IP for rate limiting — no PII stored."""
    return hashlib.sha256(ip.encode()).hexdigest()


def _client_ip(request: Request, settings: Settings) -> str:
    """The visitor's address.

    Browsers reach the API through the Next.js proxy, so the connecting address is
    the proxy's. The proxy sends the visitor's address in X-Client-IP together with
    the shared PROXY_SECRET; the header is trusted only when the secret matches, so
    a direct caller cannot pick its own address to dodge the rate limit.
    """
    if settings.proxy_secret:
        sent = request.headers.get("x-proxy-secret", "")
        if hmac.compare_digest(sent.encode(), settings.proxy_secret.encode()):
            forwarded = request.headers.get("x-client-ip", "").strip()
            if forwarded:
                return forwarded
    return request.client.host if request.client else "unknown"


async def _rate_limited(request: Request, settings: Settings) -> JSONResponse | None:
    """A 429 response if this client is over the hourly limit, else None."""
    limiter = get_rate_limiter(
        settings.rate_limit_per_hour, getattr(request.app.state, "redis", None)
    )
    decision = await limiter.hit(_client_ip(request, settings))
    if decision.allowed:
        return None
    minutes = max(decision.retry_after // 60, 1)
    return JSONResponse(
        status_code=429,
        headers={"Retry-After": str(decision.retry_after)},
        content=ErrorResponse(
            detail=ErrorDetail(
                error=ErrorCode.RATE_LIMITED,
                message=(
                    f"You have used all {decision.limit} analyses for this hour. "
                    f"Try again in about {minutes} minute{'s' if minutes != 1 else ''}."
                ),
                suggestions=["Wait for the limit to reset", "Refine an existing case instead"],
            )
        ).model_dump(),
    )


def _llm_busy(error: LLMRateLimitedError) -> JSONResponse:
    """503 when Groq's own usage limits are hit (shared by all visitors)."""
    seconds = error.retry_after
    wait = f"{seconds} seconds" if seconds < 90 else f"about {math.ceil(seconds / 60)} minutes"
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": str(seconds)},
        content=ErrorResponse(
            detail=ErrorDetail(
                error=ErrorCode.RATE_LIMITED,
                message=f"The AI model is busy right now. Try again in {wait}.",
                suggestions=["Wait a moment and analyze again"],
            )
        ).model_dump(),
    )


def jurisdiction_payload(
    location: str, jurisdiction: JurisdictionResult, incident_date: date | None
) -> dict[str, Any]:
    """What is stored as the case's jurisdiction (also returned by GET /cases/{id})."""
    return {
        "country": "India",
        "state": location,
        "domain": jurisdiction.detected_domains,
        "code": applicable_code(incident_date),
        "incident_date": incident_date.isoformat() if incident_date else None,
        "ipc_conversions": jurisdiction.ipc_conversions,
    }


def _build_analysis_response(
    case_id: uuid.UUID,
    analysis: dict[str, Any],
    from_cache: bool = False,
) -> AnalysisResponse:
    """Convert raw analysis dict to validated Pydantic response."""
    laws = [LawDetail.from_dict(law) for law in analysis.get("laws", [])]

    prosecution = analysis.get("prosecution", {})
    defense = analysis.get("defense", {})
    consequences = analysis.get("consequences", {})

    return AnalysisResponse(
        case_id=case_id,
        summary=analysis.get("summary", "Analysis unavailable."),
        timeline=analysis.get("timeline", []),
        laws=laws,
        prosecution=ProsecutionDetail(
            main_argument=prosecution.get("main_argument", "Not determined"),
            strongest_points=prosecution.get("strongest_points", []),
            burden_of_proof=prosecution.get("burden_of_proof", "Not determined"),
        ),
        defense=DefenseDetail(
            main_argument=defense.get("main_argument", "Not determined"),
            counter_points=defense.get("counter_points", []),
            possible_loopholes=defense.get("possible_loopholes", []),
        ),
        consequences=ConsequencesDetail(
            criminal=consequences.get("criminal", "Not determined"),
            civil=consequences.get("civil", "Not determined"),
            bail_status=consequences.get("bail_status", "Not determined"),
        ),
        confidence_score=min(max(float(analysis.get("confidence_score", 0.3)), 0.0), 1.0),
        missing_info=analysis.get("missing_info", []),
        from_cache=from_cache,
        disclaimer=analysis.get(
            "disclaimer",
            "This analysis is AI-generated and not legal advice. Consult a qualified lawyer.",
        ),
    )


async def _save_case(
    request: Request,
    body: CaseRequest,
    *,
    case_id: uuid.UUID,
    jurisdiction: JurisdictionResult,
    analysis: dict[str, Any],
    metadata: dict[str, Any],
    raw_llm_output: str,
    ip_hash: str,
    start_time: float,
) -> uuid.UUID:
    """Store the case and its analysis; returns the case id.

    Uses PostgreSQL when it is connected. Otherwise, or if the write fails, the
    case goes to the in-memory store, so the results page can still load it.
    """
    db_engine = getattr(request.app.state, "db_engine", None)
    if db_engine:
        try:
            from apps.api.db.base import async_session_factory
            from apps.api.db.crud import (
                create_analysis,
                create_case,
                create_request_log,
            )

            async with async_session_factory() as session:
                case = await create_case(
                    session,
                    input_text=body.case_text,
                    location=body.location,
                    jurisdiction=jurisdiction_payload(
                        body.location, jurisdiction, body.incident_date
                    ),
                    ip_hash=ip_hash,
                    status="completed",
                )
                await create_analysis(
                    session,
                    case_id=case.id,
                    summary=analysis.get("summary"),
                    timeline=analysis.get("timeline"),
                    laws=analysis.get("laws"),
                    prosecution=analysis.get("prosecution"),
                    defense=analysis.get("defense"),
                    consequences=json.dumps(analysis.get("consequences", {})),
                    missing_info=analysis.get("missing_info"),
                    confidence_score=analysis.get("confidence_score"),
                    raw_llm_output=raw_llm_output,
                )
                await create_request_log(
                    session,
                    case_id=case.id,
                    latency_ms=int((time.perf_counter() - start_time) * 1000),
                    rag_latency_ms=metadata["rag_latency_ms"],
                    llm_latency_ms=metadata["llm_latency_ms"],
                    token_count=metadata["token_count"],
                    model_version=metadata["model_version"],
                )
                await session.commit()
                logger.info("✓ Persisted case %s to database", case.id)
                return case.id
        except Exception as e:
            logger.warning("DB persistence failed, keeping case in memory: %s", e)

    from datetime import datetime

    from apps.api.models.schemas import CaseResponse, CaseStatus, JurisdictionInfo
    from apps.api.routers.cases import MOCK_DB

    MOCK_DB[str(case_id)] = CaseResponse(
        id=case_id,
        input_text=body.case_text,
        location=body.location,
        jurisdiction=JurisdictionInfo(
            **jurisdiction_payload(body.location, jurisdiction, body.incident_date)
        ),
        status=CaseStatus.COMPLETED,
        created_at=datetime.utcnow(),
        analysis=_build_analysis_response(case_id=case_id, analysis=analysis, from_cache=False),
    )
    return case_id


async def _run_pipeline(
    body: CaseRequest,
    request: Request,
    settings: Settings,
) -> dict[str, Any]:
    """
    Full analysis pipeline:
      1. Cache check
      2. Jurisdiction detection
      3. RAG retrieval
      4. LLM reasoning
      5. Cache set
      6. DB persistence
      7. Request logging

    Returns dict with: case_id, analysis, metadata, from_cache
    """
    start_time = time.perf_counter()
    case_id = uuid.uuid4()
    ip_hash = _hash_ip(_client_ip(request, settings))

    redis_client = getattr(request.app.state, "redis", None)
    pinecone_index = getattr(request.app.state, "pinecone_index", None)

    metadata: dict[str, Any] = {
        "case_id": str(case_id),
        "rag_latency_ms": 0,
        "llm_latency_ms": 0,
        "total_latency_ms": 0,
        "token_count": 0,
        "model_version": None,
        "from_cache": False,
    }

    # ── 1. Cache check ──────────────────────
    cache = CacheService(redis_client, ttl_seconds=settings.cache_ttl_seconds)
    # The incident date can switch the applicable code, so it is part of the key.
    cache_location = f"{body.location}|{body.incident_date or ''}"
    cached = await cache.get(body.case_text, cache_location)
    if cached:
        metadata["from_cache"] = True
        # Every analysis gets its own case, so the results page can load it by id.
        jurisdiction = await detect_jurisdiction(body.case_text, body.location)
        case_id = await _save_case(
            request,
            body,
            case_id=case_id,
            jurisdiction=jurisdiction,
            analysis=cached,
            metadata=metadata,
            raw_llm_output=json.dumps(cached),
            ip_hash=ip_hash,
            start_time=start_time,
        )
        metadata["case_id"] = str(case_id)
        metadata["total_latency_ms"] = int((time.perf_counter() - start_time) * 1000)
        logger.info("Cache HIT — returning cached analysis in %dms", metadata["total_latency_ms"])
        return {
            "case_id": case_id,
            "analysis": cached,
            "metadata": metadata,
            "from_cache": True,
        }

    # ── 2. Jurisdiction detection ───────────
    jurisdiction = await detect_jurisdiction(body.case_text, body.location)

    # ── 3. RAG retrieval ────────────────────
    rag_start = time.perf_counter()
    retrieved, _rag_meta = await retrieve_laws(
        query=body.case_text,
        domains=jurisdiction.detected_domains or None,
        top_k=5,
        must_include=jurisdiction.explicit_sections,
        pinecone_index=pinecone_index,
        redis_client=redis_client,
        pinecone_timeout=settings.pinecone_timeout_seconds,
    )
    metadata["rag_latency_ms"] = int((time.perf_counter() - rag_start) * 1000)

    # ── 4. LLM reasoning ───────────────────
    llm_start = time.perf_counter()
    from apps.api.services.llm_client import LLMClient

    llm_client = LLMClient()

    reasoning_result = await run_reasoning(
        case_text=body.case_text,
        location=body.location,
        domains=jurisdiction.detected_domains,
        retrieved_laws=retrieved,
        llm_client=llm_client,
        incident_date=body.incident_date,
    )
    metadata["llm_latency_ms"] = int((time.perf_counter() - llm_start) * 1000)

    analysis = reasoning_result["analysis"]
    reasoning_meta = reasoning_result["metadata"]
    metadata["token_count"] = reasoning_meta.get("token_count", 0)
    metadata["model_version"] = reasoning_meta.get("model")

    # ── 5. Cache set ────────────────────────
    # A partial analysis (the model failed) must not be served from the cache later.
    if not reasoning_meta.get("partial_response"):
        await cache.set(body.case_text, cache_location, analysis)

    # ── 6. Persistence ─────────────────────
    case_id = await _save_case(
        request,
        body,
        case_id=case_id,
        jurisdiction=jurisdiction,
        analysis=analysis,
        metadata=metadata,
        raw_llm_output=reasoning_meta.get("raw_text", json.dumps(analysis)),
        ip_hash=ip_hash,
        start_time=start_time,
    )

    metadata["total_latency_ms"] = int((time.perf_counter() - start_time) * 1000)
    metadata["case_id"] = str(case_id)

    logger.info(
        json.dumps(
            {
                "event": "analysis_complete",
                "case_id": str(case_id),
                "rag_ms": metadata["rag_latency_ms"],
                "llm_ms": metadata["llm_latency_ms"],
                "total_ms": metadata["total_latency_ms"],
                "confidence": analysis.get("confidence_score"),
                "laws_retrieved": len(retrieved),
                "from_cache": False,
            }
        )
    )

    return {
        "case_id": case_id,
        "analysis": analysis,
        "metadata": metadata,
        "from_cache": False,
    }


# ──────────────────────────────────────────────
# SSE Streaming Generator (PRD §6.1)
# ──────────────────────────────────────────────


async def _stream_analysis(
    body: CaseRequest,
    request: Request,
    settings: Settings,
) -> AsyncGenerator[dict, None]:
    """
    Stream analysis as Server-Sent Events.
    Events: summary → laws → perspectives → complete
    """
    try:
        result = await _run_pipeline(body, request, settings)
        analysis = result["analysis"]
        case_id = str(result["case_id"])

        # Event 1: Summary
        yield {
            "event": "summary",
            "data": json.dumps(
                {
                    "case_id": case_id,
                    "summary": analysis.get("summary", ""),
                    "timeline": analysis.get("timeline", []),
                }
            ),
        }
        await asyncio.sleep(0.05)

        # Event 2: Laws
        yield {
            "event": "laws",
            "data": json.dumps(
                {
                    "laws": analysis.get("laws", []),
                }
            ),
        }
        await asyncio.sleep(0.05)

        # Event 3: Perspectives
        yield {
            "event": "perspectives",
            "data": json.dumps(
                {
                    "prosecution": analysis.get("prosecution", {}),
                    "defense": analysis.get("defense", {}),
                }
            ),
        }
        await asyncio.sleep(0.05)

        # Event 4: Complete
        yield {
            "event": "complete",
            "data": json.dumps(
                {
                    "case_id": case_id,
                    "consequences": analysis.get("consequences", {}),
                    "confidence_score": analysis.get("confidence_score", 0.3),
                    "missing_info": analysis.get("missing_info", []),
                    "from_cache": result.get("from_cache", False),
                    "disclaimer": analysis.get("disclaimer", ""),
                }
            ),
        }

    except LLMRateLimitedError as e:
        yield {
            "event": "error",
            "data": json.dumps({"error": "RATE_LIMITED", "retry_after": e.retry_after}),
        }
    except Exception as e:
        logger.exception("Streaming analysis failed")
        yield {
            "event": "error",
            "data": json.dumps(
                {
                    "error": "INTERNAL_ERROR",
                    "message": str(e),
                }
            ),
        }


# ──────────────────────────────────────────────
# Route Handler
# ──────────────────────────────────────────────


@router.post(
    "/analyze-case",
    response_model=AnalysisResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        429: {"model": ErrorResponse, "description": "Rate limited"},
        500: {"model": ErrorResponse, "description": "Internal error"},
    },
    summary="Analyze a legal case",
    description=(
        "Accepts a case narrative and location, runs jurisdiction detection, "
        "RAG retrieval, and LLM reasoning to produce a structured legal analysis."
    ),
)
async def analyze_case(
    body: CaseRequest,
    request: Request,
    settings: Settings = Depends(get_current_settings),
):
    """
    Full analysis pipeline:
    1. Jurisdiction detection
    2. RAG retrieval from Pinecone
    3. LLM reasoning via Groq
    4. Structured response

    Supports streaming (SSE) via ?stream=true or body.stream=true.
    """
    limited = await _rate_limited(request, settings)
    if limited is not None:
        return limited

    # --- Streaming mode ---
    if body.stream:
        return EventSourceResponse(
            _stream_analysis(body, request, settings),
            media_type="text/event-stream",
        )

    # --- Non-streaming mode ---
    try:
        result = await _run_pipeline(body, request, settings)
        response = _build_analysis_response(
            case_id=result["case_id"],
            analysis=result["analysis"],
            from_cache=result.get("from_cache", False),
        )
        return response

    except LLMRateLimitedError as e:
        return _llm_busy(e)

    except TimeoutError:
        return JSONResponse(
            status_code=504,
            content=ErrorResponse(
                detail=ErrorDetail(
                    error=ErrorCode.LLM_TIMEOUT,
                    message="Analysis timed out. The AI model took too long to respond.",
                    suggestions=[
                        "Try again in a few seconds",
                        "Try with a shorter case description",
                    ],
                )
            ).model_dump(),
        )

    except Exception as e:
        logger.exception("Analysis failed: %s", e)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                detail=ErrorDetail(
                    error=ErrorCode.INTERNAL_ERROR,
                    message="An unexpected error occurred during analysis.",
                    suggestions=["Please try again. If the issue persists, contact support."],
                )
            ).model_dump(),
        )


# ──────────────────────────────────────────────
# Interactive Refinement
# ──────────────────────────────────────────────


@router.post(
    "/cases/{case_id}/refine",
    response_model=AnalysisResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        404: {"model": ErrorResponse, "description": "Case not found"},
        500: {"model": ErrorResponse, "description": "Internal error"},
    },
    summary="Refine analysis with follow-up answers",
    description="Appends follow-up answers to the case text and reruns the full pipeline.",
)
async def refine_case(
    case_id: uuid.UUID,
    body: RefineRequest,
    request: Request,
    settings: Settings = Depends(get_current_settings),
):
    """
    1. Fetch existing case
    2. Append Q&A to case text
    3. Re-run RAG + LLM Reasoning
    4. Update DB (overwrite analysis to reflect refined version)
    """
    limited = await _rate_limited(request, settings)
    if limited is not None:
        return limited

    db_engine = getattr(request.app.state, "db_engine", None)
    try:
        from apps.api.db.base import async_session_factory
        from apps.api.db.crud import get_case_by_id, update_analysis
        from apps.api.routers.cases import MOCK_DB

        # Cases saved without the database (or when a write failed) live in memory.
        in_memory = not db_engine or str(case_id) in MOCK_DB

        if in_memory:
            mock_case = MOCK_DB.get(str(case_id))
            if not mock_case:
                return JSONResponse(
                    status_code=404,
                    content=ErrorResponse(
                        detail=ErrorDetail(
                            error=ErrorCode.INTERNAL_ERROR, message=f"Case {case_id} not found."
                        )
                    ).model_dump(),
                )
            case_location = mock_case.location
            new_text = mock_case.input_text
            incident_date = mock_case.jurisdiction.incident_date if mock_case.jurisdiction else None
        else:
            async with async_session_factory() as session:
                case = await get_case_by_id(session, case_id, load_analysis=False)
                if not case:
                    return JSONResponse(
                        status_code=404,
                        content=ErrorResponse(
                            detail=ErrorDetail(
                                error=ErrorCode.INTERNAL_ERROR, message=f"Case {case_id} not found."
                            )
                        ).model_dump(),
                    )
                case_location = case.location
                new_text = case.input_text
                stored = case.jurisdiction or {}
                raw_date = stored.get("incident_date") if isinstance(stored, dict) else None
                incident_date = date.fromisoformat(raw_date) if raw_date else None

        # Append Q&A to case text
        new_text += "\n\nFollow-up Context provided by the user:"
        for answer in body.answers:
            new_text += f"\n- Q: {answer.question}\n- A: {answer.answer}"

        if not in_memory:
            async with async_session_factory() as session:
                case = await get_case_by_id(session, case_id, load_analysis=False)
                if case is not None:
                    case.input_text = new_text
                    await session.commit()
        else:
            mock_case = MOCK_DB.get(str(case_id))
            if mock_case:
                mock_case.input_text = new_text

        # Create mock CaseRequest to reuse jurisdiction & RAG
        # For simplicity, we just run the services directly
        jurisdiction = await detect_jurisdiction(new_text, case_location or "")

        redis_client = getattr(request.app.state, "redis", None)
        pinecone_index = getattr(request.app.state, "pinecone_index", None)

        retrieved, _rag_meta = await retrieve_laws(
            query=new_text,
            domains=jurisdiction.detected_domains or None,
            top_k=5,
            must_include=jurisdiction.explicit_sections,
            pinecone_index=pinecone_index,
            redis_client=redis_client,
            pinecone_timeout=settings.pinecone_timeout_seconds,
        )

        from apps.api.services.llm_client import LLMClient

        llm_client = LLMClient()

        reasoning_result = await run_reasoning(
            case_text=new_text,
            location=case_location or "India",
            domains=jurisdiction.detected_domains,
            retrieved_laws=retrieved,
            llm_client=llm_client,
            incident_date=incident_date,
        )

        analysis = reasoning_result["analysis"]
        reasoning_meta = reasoning_result["metadata"]

        if not in_memory:
            async with async_session_factory() as session:
                await update_analysis(
                    session,
                    case_id=case_id,
                    summary=analysis.get("summary"),
                    timeline=analysis.get("timeline"),
                    laws=analysis.get("laws"),
                    prosecution=analysis.get("prosecution"),
                    defense=analysis.get("defense"),
                    consequences=json.dumps(analysis.get("consequences", {})),
                    missing_info=analysis.get("missing_info"),
                    confidence_score=analysis.get("confidence_score"),
                    raw_llm_output=reasoning_meta.get("raw_text", json.dumps(analysis)),
                )
                await session.commit()
            logger.info("✓ Refined case %s in database", case_id)

        response = _build_analysis_response(
            case_id=case_id,
            analysis=analysis,
            from_cache=False,
        )

        if in_memory:
            mock_case = MOCK_DB.get(str(case_id))
            if mock_case:
                mock_case.analysis = response

        return response

    except LLMRateLimitedError as e:
        return _llm_busy(e)

    except Exception as e:
        logger.exception("Refinement failed: %s", e)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                detail=ErrorDetail(
                    error=ErrorCode.INTERNAL_ERROR,
                    message="An unexpected error occurred during refinement.",
                    suggestions=["Please try again."],
                )
            ).model_dump(),
        )


# ──────────────────────────────────────────────
# Quick Jurisdiction Detect (for live badges)
# ──────────────────────────────────────────────


@router.post(
    "/detect-jurisdiction",
    summary="Quick jurisdiction detection for real-time UI",
    description=(
        "Live 'Likely sections' badges: keyword matches, then Pinecone vector "
        "matches for narratives that use none of the keywords."
    ),
)
async def detect_jurisdiction_endpoint(
    body: dict,
    request: Request,
):
    """Returns jurisdiction badges as user types (PRD §7.1 micro-interaction)."""
    from apps.api.services.jurisdiction import (
        MAX_BADGES,
        badge_for,
        ipc_conversions,
        quick_detect,
    )
    from apps.api.services.law_catalog import all_laws
    from apps.api.services.retrieval import vector_laws

    text = str(body.get("text", ""))[:5000]
    if len(text) < 10:
        return {"badges": [], "conversions": []}

    badges = quick_detect(text)
    # Short fragments embed poorly; wait for a sentence before asking Pinecone.
    if len(badges) < MAX_BADGES and len(text) >= LIVE_VECTOR_MIN_CHARS:
        pinecone_index = getattr(request.app.state, "pinecone_index", None)
        shown = {b["section"] for b in badges}
        catalog = all_laws()
        for law in await vector_laws(
            text, pinecone_index, top_k=MAX_BADGES, timeout=LIVE_VECTOR_TIMEOUT
        ):
            if law.section_id in catalog and law.section_id not in shown:
                badges.append(badge_for(catalog[law.section_id]))
                shown.add(law.section_id)
        badges = badges[:MAX_BADGES]

    return {"badges": badges, "conversions": ipc_conversions(text)}


# Live badges ask Pinecone only once the narrative is at least this long.
LIVE_VECTOR_MIN_CHARS = 30
# Covers the embed call plus the search, even on a connection that went cold.
LIVE_VECTOR_TIMEOUT = 5.0
