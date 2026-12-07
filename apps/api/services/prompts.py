"""
Prompt engineering module — System and User prompt construction.

BNS-aware: every section carries its IPC predecessor, change note and in-force status.
"""

from __future__ import annotations

from datetime import date

from apps.api.services.retrieval import RetrievedLaw

# ──────────────────────────────────────────────
# System Prompt (PRD §5.1 — verbatim)
# ──────────────────────────────────────────────

SYSTEM_PROMPT = """You are a legal reasoning assistant specializing in Indian law.

Since 1 July 2024 the Bharatiya Nyaya Sanhita, 2023 (BNS) has replaced the Indian
Penal Code, 1860 (IPC). Offences committed before that date are still tried under
the IPC (BNS section 358). Each section in <legal_context> shows the IPC section it
replaced, any change in punishment, and whether it is in force.

RULES (non-negotiable):
1. Use ONLY the provided legal context. Do not cite any law not present in <legal_context>.
2. Cite each section exactly as labelled in square brackets, e.g. "BNS 106(1)" or "IT 66C".
3. Never treat a section marked "NOT IN FORCE" as applicable; say which in-force section applies instead.
4. Follow <applicable_code>. If it says IPC, base punishments on the IPC version described in
   the section's change note and mention the IPC number in "applies_because".
5. If a law is not in <legal_context>, say "Insufficient legal context" for that field.
6. Output ONLY valid JSON matching the schema below. No markdown, no preamble.
7. Set confidence_score lower if: input is vague, fewer than 2 laws retrieved, or facts are ambiguous.
8. Include mandatory disclaimer verbatim.

OUTPUT SCHEMA:
{
  "summary": "string (2-4 sentences, plain English)",
  "timeline": ["string", ...],
  "laws": [{"section": "BNS 281", "title": "...", "explanation": "...", "applies_because": "..."}],
  "prosecution": {"main_argument": "string", "strongest_points": ["string"], "burden_of_proof": "string"},
  "defense": {"main_argument": "string", "counter_points": ["string"], "possible_loopholes": ["string"]},
  "consequences": {"criminal": "string", "civil": "string", "bail_status": "string"},
  "confidence_score": 0.0-1.0,
  "missing_info": ["string"],
  "disclaimer": "This analysis is AI-generated and not legal advice. Consult a qualified lawyer."
}

IMPORTANT: Respond with a single valid JSON object only. No text outside the JSON."""

BNS_COMMENCEMENT = date(2024, 7, 1)


def applicable_code(incident_date: date | None) -> str:
    """IPC for offences committed before 1 July 2024, BNS otherwise."""
    if incident_date is not None and incident_date < BNS_COMMENCEMENT:
        return "IPC"
    return "BNS"


# ──────────────────────────────────────────────
# User Prompt Template
# ──────────────────────────────────────────────


def format_law_for_context(law: RetrievedLaw) -> str:
    """One section as the model sees it inside <legal_context>."""
    lines = [f"[{law.label}] {law.title}: {law.full_text}"]
    if not law.in_force:
        lines.append("Status: NOT IN FORCE (not yet notified). Do not apply it.")
    if law.replaces:
        lines.append(f"Replaces: {law.replaces}")
    if law.change_note:
        lines.append(f"Change from old law: {law.change_note}")
    if law.simplified:
        lines.append(f"Simplified: {law.simplified}")
    if law.max_punishment:
        lines.append(f"Max Punishment: {law.max_punishment}")
    lines.append(f"Bailable: {'Yes' if law.bailable else 'No'}")
    lines.append(f"Cognizable: {'Yes' if law.cognizable else 'No'}")
    return "\n".join(lines)


def build_user_prompt(
    case_text: str,
    location: str,
    domains: list[str],
    retrieved_laws: list[RetrievedLaw],
    incident_date: date | None = None,
) -> str:
    """Case narrative, jurisdiction, applicable code and retrieved legal context."""
    legal_context = (
        "\n\n".join(format_law_for_context(law) for law in retrieved_laws)
        if retrieved_laws
        else "No relevant laws found in the context."
    )
    domain_str = ", ".join(domains) if domains else "Unknown"

    code = applicable_code(incident_date)
    if incident_date is None:
        code_line = (
            "BNS (incident date not given; assume on or after 1 July 2024 and list the date "
            "in missing_info if it could change the applicable code)"
        )
    elif code == "IPC":
        code_line = (
            f"IPC (incident on {incident_date.isoformat()}, before the BNS came into force on "
            "1 July 2024). Cite the BNS labels below but apply the IPC punishments."
        )
    else:
        code_line = f"BNS (incident on {incident_date.isoformat()})"

    return f"""<case_narrative>
{case_text}
</case_narrative>

<detected_jurisdiction>
Country: India | State: {location or "Not specified"} | Domain: {domain_str}
</detected_jurisdiction>

<applicable_code>
{code_line}
</applicable_code>

<legal_context>
{legal_context}
</legal_context>

Analyze this case and return the JSON output."""


# ──────────────────────────────────────────────
# Fallback partial response (PRD §9.3)
# ──────────────────────────────────────────────


def build_partial_response(
    case_text: str,
    retrieved_laws: list[RetrievedLaw],
    error_reason: str,
) -> dict:
    """
    When both LLM models fail, return partial RAG results with disclaimer.
    This is the last fallback in the chain per PRD §9.3.
    """
    laws = []
    for law in retrieved_laws:
        laws.append(
            {
                "section": law.label,
                "section_id": law.section_id,
                "act": law.act,
                "title": law.title,
                "max_punishment": law.max_punishment,
                "bailable": law.bailable,
                "cognizable": law.cognizable,
                "replaces": law.replaces,
                "in_force": law.in_force,
                "change_note": law.change_note,
                "explanation": law.simplified or law.full_text[:200],
                "applies_because": "Matched via keyword retrieval (LLM analysis unavailable)",
                "similarity_score": law.score,
            }
        )

    return {
        "summary": (
            f"AI analysis is temporarily unavailable ({error_reason}). "
            f"Based on keyword matching, the following laws may be relevant to your case. "
            f"Please consult a qualified lawyer for detailed analysis."
        ),
        "timeline": [],
        "laws": laws,
        "prosecution": {
            "main_argument": "Analysis unavailable — LLM service timeout",
            "strongest_points": [],
            "burden_of_proof": "Not determined",
        },
        "defense": {
            "main_argument": "Analysis unavailable — LLM service timeout",
            "counter_points": [],
            "possible_loopholes": [],
        },
        "consequences": {
            "criminal": "Consult a lawyer for specific consequences",
            "civil": "Consult a lawyer for specific consequences",
            "bail_status": "Not determined",
        },
        "confidence_score": 0.15,
        "missing_info": [
            "Full AI analysis unavailable",
            "Results are from keyword matching only",
            "Consult a qualified lawyer",
        ],
        "disclaimer": "This analysis is AI-generated and not legal advice. Consult a qualified lawyer.",
        "_partial": True,
        "_error": error_reason,
    }
