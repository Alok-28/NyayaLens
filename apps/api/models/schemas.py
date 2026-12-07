"""
Pydantic v2 schemas for all API request/response contracts.
Matches PRD Section 6 — API Contract.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────


class CaseStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ErrorCode(str, Enum):
    INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"
    JURISDICTION_UNKNOWN = "JURISDICTION_UNKNOWN"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    RAG_FAILURE = "RAG_FAILURE"
    RATE_LIMITED = "RATE_LIMITED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class StreamEvent(str, Enum):
    SUMMARY = "summary"
    LAWS = "laws"
    PERSPECTIVES = "perspectives"
    COMPLETE = "complete"
    ERROR = "error"


# ──────────────────────────────────────────────
# Request Schemas
# ──────────────────────────────────────────────


class CaseRequest(BaseModel):
    """POST /analyze-case request body."""

    case_text: str = Field(
        ...,
        min_length=50,
        max_length=3000,
        description="Detailed narrative of the legal case.",
        examples=["A car hit a pedestrian while speeding on MG Road, Pune..."],
    )
    location: str = Field(
        default="",
        max_length=100,
        description="Location/state where the incident occurred.",
        examples=["Pune", "Maharashtra"],
    )
    incident_date: date | None = Field(
        default=None,
        description=(
            "Date of the incident. Offences before 1 July 2024 are analysed under the IPC, "
            "later ones under the BNS."
        ),
        examples=["2025-03-12"],
    )
    stream: bool = Field(
        default=False,
        description="If true, response is streamed via SSE.",
    )
    groq_api_key: str | None = Field(
        default=None,
        description="Optional Groq API key from the frontend to bypass system settings.",
    )

    @field_validator("incident_date")
    @classmethod
    def validate_incident_date(cls, v: date | None) -> date | None:
        if v is not None and v > date.today():
            raise ValueError("Incident date cannot be in the future.")
        return v

    @field_validator("case_text")
    @classmethod
    def validate_case_text(cls, v: str) -> str:
        stripped = v.strip()
        if len(stripped.split()) < 10:
            raise ValueError(
                "Case description must contain at least 10 words for meaningful analysis."
            )
        return stripped


class FeedbackRequest(BaseModel):
    """POST /feedback request body."""

    case_id: UUID
    helpful: bool
    comment: str | None = Field(default=None, max_length=500)


class RefineAnswer(BaseModel):
    """Single follow-up question and answer."""

    question: str
    answer: str


class RefineRequest(BaseModel):
    """POST /cases/{case_id}/refine request body."""

    answers: list[RefineAnswer]
    groq_api_key: str | None = Field(
        default=None,
        description="Optional Groq API key from the frontend to bypass system settings.",
    )


# ──────────────────────────────────────────────
# Response Sub-Schemas
# ──────────────────────────────────────────────


class LawDetail(BaseModel):
    """Single applicable law entry.

    ``section`` to ``applies_because`` come from the model; the remaining
    fields are copied from the bundled dataset by the hallucination guard.
    """

    section: str = Field(..., examples=["BNS 281"])
    title: str = Field(..., examples=["Rash driving or riding on a public way"])
    explanation: str
    applies_because: str
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    section_id: str | None = None
    act: str | None = None
    replaces: str | None = Field(default=None, examples=["IPC 279"])
    max_punishment: str | None = None
    bailable: bool | None = None
    cognizable: bool | None = None
    in_force: bool = True
    change_note: str | None = None
    cited_as: str | None = Field(
        default=None, description="How the model wrote the section, if it was corrected."
    )

    @classmethod
    def from_dict(cls, law: dict[str, Any]) -> LawDetail:
        """Build from a stored or freshly validated law dict, tolerating gaps."""
        return cls(
            section=law.get("section", "Unknown"),
            title=law.get("title", ""),
            explanation=law.get("explanation", ""),
            applies_because=law.get("applies_because", ""),
            similarity_score=min(max(float(law.get("similarity_score", 0.5)), 0.0), 1.0),
            section_id=law.get("section_id"),
            act=law.get("act"),
            replaces=law.get("replaces"),
            max_punishment=law.get("max_punishment"),
            bailable=law.get("bailable"),
            cognizable=law.get("cognizable"),
            in_force=law.get("in_force", True),
            change_note=law.get("change_note"),
            cited_as=law.get("cited_as"),
        )


class ProsecutionDetail(BaseModel):
    """Prosecution perspective."""

    main_argument: str
    strongest_points: list[str]
    burden_of_proof: str


class DefenseDetail(BaseModel):
    """Defense perspective."""

    main_argument: str
    counter_points: list[str]
    possible_loopholes: list[str]


class ConsequencesDetail(BaseModel):
    """Potential legal consequences."""

    criminal: str
    civil: str
    bail_status: str


class JurisdictionInfo(BaseModel):
    """Detected jurisdiction metadata."""

    country: str = "India"
    state: str | None = None
    domain: list[str] = Field(default_factory=list)
    code: str = Field(default="BNS", description="BNS, or IPC for incidents before 1 July 2024.")
    incident_date: date | None = None
    ipc_conversions: list[str] = Field(
        default_factory=list,
        description='IPC sections named in the narrative, e.g. "IPC 420 → BNS 318(4)".',
    )


# ──────────────────────────────────────────────
# Response Schemas
# ──────────────────────────────────────────────


class AnalysisResponse(BaseModel):
    """Full analysis result — used for non-streaming response."""

    case_id: UUID
    summary: str
    timeline: list[str]
    laws: list[LawDetail]
    prosecution: ProsecutionDetail
    defense: DefenseDetail
    consequences: ConsequencesDetail
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    missing_info: list[str]
    from_cache: bool = False
    disclaimer: str = (
        "This analysis is AI-generated and not legal advice. Consult a qualified lawyer."
    )


class CaseResponse(BaseModel):
    """GET /cases/:id response."""

    id: UUID
    input_text: str
    location: str | None
    jurisdiction: JurisdictionInfo | None
    status: CaseStatus
    created_at: datetime
    analysis: AnalysisResponse | None = None


class CaseListItem(BaseModel):
    """Summary item for case listing."""

    id: UUID
    summary_preview: str = Field(..., max_length=200)
    status: CaseStatus
    confidence_score: float | None = None
    created_at: datetime


class CaseListResponse(BaseModel):
    """GET /cases response (paginated)."""

    cases: list[CaseListItem]
    total: int
    page: int
    page_size: int
    has_next: bool


# ──────────────────────────────────────────────
# Error Schemas
# ──────────────────────────────────────────────


class ErrorDetail(BaseModel):
    """Structured error response matching PRD Section 6.3."""

    error: ErrorCode
    message: str
    suggestions: list[str] = Field(default_factory=list)
    min_length: int | None = None


class ErrorResponse(BaseModel):
    """Wrapper for error responses."""

    detail: ErrorDetail


# ──────────────────────────────────────────────
# Health Check
# ──────────────────────────────────────────────


class ServiceHealth(BaseModel):
    """Individual service health status."""

    status: str  # "ok" | "degraded" | "down"
    latency_ms: int | None = None
    message: str | None = None


class HealthResponse(BaseModel):
    """GET /health response."""

    status: str  # "healthy" | "degraded" | "unhealthy"
    version: str
    services: dict[str, ServiceHealth]
    uptime_seconds: float


# ──────────────────────────────────────────────
# Law lookup (IPC ↔ BNS converter)
# ──────────────────────────────────────────────


class ConversionRow(BaseModel):
    """One row of the IPC ↔ BNS correspondence table."""

    ipc: str | None
    bns: str | None
    title: str
    note: str = ""
    section_id: str | None = Field(
        default=None, description="Set when the BNS section is in the citable dataset."
    )


class LawRecordOut(BaseModel):
    """A section from the bundled dataset."""

    section_id: str
    label: str
    act: str
    act_name: str
    number: str
    title: str
    full_text: str
    simplified: str
    domain: str
    max_punishment: str
    bailable: bool
    cognizable: bool
    replaces: str
    in_force: bool
    change_note: str


class ConvertResponse(BaseModel):
    """GET /convert response."""

    query: str
    direction: str  # "ipc_to_bns" | "bns_to_ipc"
    matches: list[ConversionRow]
    laws: list[LawRecordOut]
