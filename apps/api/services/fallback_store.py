"""
Keyword retrieval used when Pinecone is not configured or is slow.

Reads the same bundled dataset as everything else (``law_catalog``), so the
keyword path and the vector path can never drift apart. Unlike a plain
substring search it:

* matches whole words only ("rape" never matches "grape"),
* skips death-only sections (BNS 106, 103, 105, 80) unless the narrative
  says someone died, and
* returns a real relevance score from the number of distinct keyword hits
  instead of a flat 0.50.
"""

from __future__ import annotations

import logging

from apps.api.services.law_catalog import LawRecord, all_laws, keyword_pattern, mentions_any

logger = logging.getLogger("nyayalens.fallback")

# Kept for code that imported the old names.
FallbackLaw = LawRecord


def __getattr__(name: str) -> dict[str, LawRecord]:
    if name == "FALLBACK_LAWS":
        return all_laws()
    raise AttributeError(name)


def keyword_score(hits: int) -> float:
    """0.45 for one hit, rising 0.1 per extra distinct keyword, capped at 0.9."""
    return round(min(0.35 + 0.1 * hits, 0.9), 2) if hits else 0.0


def keyword_search_scored(
    case_text: str,
    domains: list[str] | None = None,
    top_k: int = 5,
) -> list[tuple[LawRecord, float]]:
    """Laws whose keywords appear in the text, best first, with a 0 to 1 score."""
    scored: list[tuple[LawRecord, int]] = []

    for law in all_laws().values():
        if domains and law.domain not in domains:
            continue
        if law.requires_any and not mentions_any(case_text, law.requires_any):
            continue
        hits = sum(1 for kw in law.keywords if keyword_pattern(kw).search(case_text))
        if hits:
            scored.append((law, hits))

    # More hits first; sections in force before those that are not.
    scored.sort(key=lambda item: (item[1], item[0].in_force), reverse=True)
    results = [(law, keyword_score(hits)) for law, hits in scored[:top_k]]
    logger.info(
        "Keyword fallback returned %d results (from %d candidates)", len(results), len(scored)
    )
    return results


def keyword_search(
    case_text: str,
    domains: list[str] | None = None,
    top_k: int = 5,
) -> list[LawRecord]:
    """Same as ``keyword_search_scored`` without the scores."""
    return [law for law, _ in keyword_search_scored(case_text, domains, top_k)]
