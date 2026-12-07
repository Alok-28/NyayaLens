"""
Jurisdiction Engine — Two-pass legal domain detection.

Pass 1: Keywords from laws.json (whole-word) + explicit section references.
        Old IPC references are translated to their BNS equivalents.
Pass 2: Entity-signal fallback for narratives with no offence keywords.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TypedDict

from apps.api.services.law_catalog import (
    LawRecord,
    all_laws,
    bns_law_for_ipc,
    get_law,
    ipc_to_bns,
    keyword_pattern,
    mentions_any,
    section_key,
)

logger = logging.getLogger("nyayalens.jurisdiction")


# ──────────────────────────────────────────────
# Result Type
# ──────────────────────────────────────────────


@dataclass
class JurisdictionResult:
    """Result of jurisdiction detection."""

    detected_domains: list[str] = field(default_factory=list)
    matched_sections: list[str] = field(default_factory=list)
    confidence: float = 0.0
    location: str | None = None
    method: str = "none"  # "keyword" | "ner" | "combined"
    raw_matches: dict[str, list[str]] = field(default_factory=dict)
    explicit_sections: list[str] = field(default_factory=list)
    ipc_conversions: list[str] = field(default_factory=list)


# ──────────────────────────────────────────────
# Pass 1 — Keyword index (built from laws.json)
# ──────────────────────────────────────────────


@lru_cache(maxsize=1)
def keyword_index() -> dict[str, list[str]]:
    """keyword → section ids, derived from the dataset so it never drifts."""
    index: dict[str, list[str]] = {}
    for law in all_laws().values():
        for kw in law.keywords:
            index.setdefault(kw, []).append(law.section_id)
    return index


# Explicit references such as "IPC 420", "BNS 318(4)", "section 66C IT Act".
_SUB = r"(?:\s*\(\s*\d+\s*\))?(?:\s*\(\s*[a-z]\s*\))?"
EXPLICIT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("BNS", re.compile(r"\bBNS\s*(?:section\s*|s\.\s*)?(\d{1,3}[A-Z]?" + _SUB + ")", re.I)),
    ("IPC", re.compile(r"\bIPC\s*(?:section\s*|s\.\s*)?(\d{1,3}[A-Z]{0,2})\b", re.I)),
    ("IT", re.compile(r"\bIT\s+(?:Act\s+)?(?:section\s+)?(\d{2}[A-Z]?)\b")),
    ("MVA", re.compile(r"\bMVA?\s+(?:section\s+)?(\d{1,3})\b", re.I)),
]
SECTION_PATTERN = re.compile(r"\b(?:section|sec\.?|u/s)\s*(\d{1,3}[A-Z]{0,2}" + _SUB + ")", re.I)

# Kept for API compatibility; the detection itself reads the dataset.
ACT_DOMAIN_MAP: dict[str, str] = {
    "BNS": "criminal",
    "IPC": "criminal",
    "IT": "cyber",
    "MVA": "traffic_criminal",
    "PWDVA": "domestic",
}


# ──────────────────────────────────────────────
# Confidence Scoring (PRD §4.2)
# ──────────────────────────────────────────────


def compute_input_confidence(
    case_text: str,
    matched_sections: list[str],
    keyword_match_count: int,
    retrieval_scores: list[float] | None = None,
) -> float:
    """
    Pre-LLM confidence scoring per PRD §4.2.

    Factors:
      1. Input length (more context = higher confidence) — weight 0.3
      2. Average retrieval similarity score — weight 0.4
      3. Keyword match count — weight 0.2
      4. Penalty for vague inputs — -0.15
    """
    score = 0.0

    # Factor 1: Input length (capped at 0.3)
    word_count = len(case_text.split())
    score += min(word_count / 100, 0.3)

    # Factor 2: Average retrieval similarity (weight 0.4)
    if retrieval_scores:
        avg_sim = sum(retrieval_scores) / len(retrieval_scores)
        score += avg_sim * 0.4
    elif matched_sections:
        # If no retrieval scores, use keyword confidence
        score += min(len(matched_sections) / 5, 0.3)

    # Factor 3: Keyword match count (weight 0.2)
    score += min(keyword_match_count / 5, 0.2)

    # Factor 4: Penalty for vague inputs
    if word_count < 30:
        score -= 0.15

    # Additional bonus for explicit section references
    if matched_sections:
        score += min(len(matched_sections) * 0.02, 0.1)

    return round(min(max(score, 0.0), 1.0), 2)


# ──────────────────────────────────────────────
# Pass 1: Keyword + Regex Matching
# ──────────────────────────────────────────────


def _resolve_reference(act: str, number: str) -> tuple[str | None, str]:
    """Map an explicit reference to a citable section id and a display note."""
    key = section_key(f"{act} {number}")
    if not key:
        return None, ""
    if act == "IPC":
        law = bns_law_for_ipc(number)
        rows = ipc_to_bns(number)
        if law:
            return law.section_id, f"{key} → {law.label}"
        if rows and rows[0].get("bns"):
            return None, f"{key} → BNS {rows[0]['bns']}"
        if rows:
            return None, f"{key} has no BNS equivalent"
        return None, ""
    law = get_law(key)
    if law is None and "(" in key:
        # "BNS 125(b)" → the dataset stores "BNS 125" with both clauses.
        law = get_law(re.sub(r"\([a-z]\)$", "", key))
    return (law.section_id, key) if law else (None, key)


def _keyword_pass(
    case_text: str,
) -> tuple[set[str], set[str], int, dict[str, list[str]], set[str], list[str]]:
    """
    Deterministic keyword and regex-based detection.

    Returns:
        (matched_sections, detected_domains, match_count, raw_matches,
         explicit_sections, conversions)
    """
    laws = all_laws()
    matched_sections: set[str] = set()
    explicit_sections: set[str] = set()
    conversions: list[str] = []
    detected_domains: set[str] = set()
    match_count = 0
    raw_matches: dict[str, list[str]] = {}

    # --- Keyword matching (whole words only) ---
    for keyword, section_ids in keyword_index().items():
        if not keyword_pattern(keyword).search(case_text):
            continue
        usable = [
            sid
            for sid in section_ids
            if not laws[sid].requires_any or mentions_any(case_text, laws[sid].requires_any)
        ]
        if not usable:
            continue
        match_count += 1
        raw_matches[keyword] = usable
        for sid in usable:
            matched_sections.add(sid)
            detected_domains.add(laws[sid].domain)

    # --- Explicit references: "IPC 420", "BNS 318(4)", "IT Act 66C" ---
    def add_reference(act: str, number: str, original: str) -> None:
        nonlocal match_count
        section_id, note = _resolve_reference(act, number)
        match_count += 1
        if note and note not in conversions and act == "IPC":
            conversions.append(note)
        if section_id:
            matched_sections.add(section_id)
            explicit_sections.add(section_id)
            detected_domains.add(laws[section_id].domain)
            raw_matches[original] = [section_id]
        else:
            detected_domains.add(ACT_DOMAIN_MAP.get(act, "criminal"))

    for act, pattern in EXPLICIT_PATTERNS:
        for m in pattern.finditer(case_text):
            add_reference(act, m.group(1), m.group(0).strip())

    # --- Generic "section X" with the act named nearby ---
    for m in SECTION_PATTERN.finditer(case_text):
        window = case_text[max(0, m.start() - 40) : m.end() + 40].lower()
        if "bns" in window or "nyaya" in window:
            act = "BNS"
        elif "ipc" in window or "penal" in window:
            act = "IPC"
        elif "motor" in window or "mva" in window:
            act = "MVA"
        elif "it act" in window or "information technology" in window:
            act = "IT"
        else:
            continue
        add_reference(act, m.group(1), m.group(0).strip())

    return (
        matched_sections,
        detected_domains,
        match_count,
        raw_matches,
        explicit_sections,
        conversions,
    )


# ──────────────────────────────────────────────
# Pass 2: Entity Extraction Fallback
# ──────────────────────────────────────────────

# Entity keywords for domain classification when no keyword matches
ENTITY_DOMAIN_SIGNALS: dict[str, list[str]] = {
    "traffic_criminal": [
        "vehicle",
        "car",
        "truck",
        "bus",
        "bike",
        "motorcycle",
        "auto",
        "road",
        "highway",
        "street",
        "intersection",
        "signal",
        "traffic",
        "driver",
        "pedestrian",
        "accident",
        "collision",
        "crash",
        "speed",
    ],
    "cyber": [
        "computer",
        "laptop",
        "phone",
        "mobile",
        "internet",
        "online",
        "website",
        "email",
        "password",
        "account",
        "social media",
        "facebook",
        "instagram",
        "whatsapp",
        "twitter",
        "youtube",
        "software",
        "app",
        "data",
        "server",
        "network",
    ],
    "domestic": [
        "husband",
        "wife",
        "marriage",
        "married",
        "in-laws",
        "mother-in-law",
        "father-in-law",
        "matrimonial",
        "divorce",
        "dowry",
        "alimony",
        "domestic",
        "family",
    ],
    "consumer": [
        "product",
        "service",
        "warranty",
        "refund",
        "defective",
        "customer",
        "company",
        "brand",
        "purchase",
        "bought",
        "paid",
        "e-commerce",
        "delivery",
        "seller",
        "manufacturer",
    ],
    "property": [
        "property",
        "land",
        "house",
        "flat",
        "apartment",
        "building",
        "tenant",
        "landlord",
        "rent",
        "lease",
        "deed",
        "registry",
        "encroachment",
        "possession",
        "boundary",
        "plot",
    ],
    "criminal": [
        "police",
        "fir",
        "complaint",
        "arrested",
        "jail",
        "bail",
        "court",
        "magistrate",
        "judge",
        "lawyer",
        "advocate",
        "prison",
        "custody",
        "charge sheet",
    ],
}


def _entity_fallback(case_text: str) -> tuple[set[str], int]:
    """
    Simple entity-based domain detection for unmatched cases.
    Uses keyword signals instead of spaCy NER for reliability.

    Returns:
        (detected_domains, signal_count)
    """
    text_lower = case_text.lower()
    domain_scores: dict[str, int] = {}

    for domain, signals in ENTITY_DOMAIN_SIGNALS.items():
        count = sum(1 for signal in signals if signal in text_lower)
        if count > 0:
            domain_scores[domain] = count

    if not domain_scores:
        return set(), 0

    # Return domains sorted by signal count, keep top 2
    sorted_domains = sorted(domain_scores.items(), key=lambda x: x[1], reverse=True)
    top_domains = {d for d, _ in sorted_domains[:2]}
    total_signals = sum(c for _, c in sorted_domains[:2])

    return top_domains, total_signals


# ──────────────────────────────────────────────
# Main Detection Function
# ──────────────────────────────────────────────


async def detect_jurisdiction(
    case_text: str,
    location: str = "",
    retrieval_scores: list[float] | None = None,
) -> JurisdictionResult:
    """
    Two-pass jurisdiction detection per PRD §4.1.

    Pass 1: Keyword map + regex (fast, deterministic)
    Pass 2: Entity signal fallback (for unmatched cases)

    Args:
        case_text: The full case narrative.
        location: Optional location/state.
        retrieval_scores: Optional similarity scores from RAG retrieval.

    Returns:
        JurisdictionResult with domains, sections, and confidence.
    """
    # --- Pass 1: Keyword + Regex ---
    (
        matched_sections,
        detected_domains,
        match_count,
        raw_matches,
        explicit_sections,
        conversions,
    ) = _keyword_pass(case_text)

    method = "keyword"

    # --- Pass 2: Entity fallback (if Pass 1 found nothing) ---
    if not detected_domains:
        logger.info("Pass 1 found no matches — running entity fallback")
        fallback_domains, signal_count = _entity_fallback(case_text)
        detected_domains = fallback_domains
        match_count += signal_count
        method = "ner" if fallback_domains else "none"
    elif not matched_sections:
        # Domains detected but no specific sections
        fallback_domains, signal_count = _entity_fallback(case_text)
        detected_domains |= fallback_domains
        match_count += signal_count
        method = "combined"

    # --- Confidence scoring ---
    confidence = compute_input_confidence(
        case_text=case_text,
        matched_sections=list(matched_sections),
        keyword_match_count=match_count,
        retrieval_scores=retrieval_scores,
    )

    result = JurisdictionResult(
        detected_domains=sorted(detected_domains),
        matched_sections=sorted(matched_sections),
        confidence=confidence,
        location=location or None,
        method=method,
        raw_matches=raw_matches,
        explicit_sections=sorted(explicit_sections),
        ipc_conversions=conversions,
    )

    logger.info(
        "Jurisdiction detected: domains=%s, sections=%d, confidence=%.2f, method=%s",
        result.detected_domains,
        len(result.matched_sections),
        result.confidence,
        result.method,
    )

    return result


# ──────────────────────────────────────────────
# Quick-detect for live typing (frontend badges)
# ──────────────────────────────────────────────


class Badge(TypedDict):
    section: str
    label: str
    title: str
    replaces: str
    in_force: bool


def quick_detect(text: str) -> list[Badge]:
    """
    Fast synchronous detection for the live badges on the input form.

    Each badge carries the BNS label plus the IPC section it replaced, so the
    UI can show "BNS 106(1) · was IPC 304A" while the user types.
    """
    matched_sections, _, _, raw_matches, explicit, _ = _keyword_pass(text)
    laws = all_laws()

    hits: dict[str, int] = {}
    for section_ids in raw_matches.values():
        for sid in section_ids:
            hits[sid] = hits.get(sid, 0) + 1

    # Sections the user named first, then by keyword hits, in-force before not.
    ordered = sorted(
        matched_sections,
        key=lambda sid: (sid not in explicit, -hits.get(sid, 0), not laws[sid].in_force, sid),
    )
    return [badge_for(laws[sid]) for sid in ordered][:MAX_BADGES]


# The form shows at most this many "Likely sections" badges.
MAX_BADGES = 6


def badge_for(law: LawRecord) -> Badge:
    """One live badge: the BNS label, its title and the IPC section it replaced."""
    return {
        "section": law.section_id,
        "label": law.label,
        "title": law.title,
        "replaces": law.replaces if law.replaces.startswith("IPC") else "",
        "in_force": law.in_force,
    }


def ipc_conversions(text: str) -> list[str]:
    """Notes such as "IPC 420 → BNS 318(4)" for IPC sections named in the text."""
    return _keyword_pass(text)[5]
