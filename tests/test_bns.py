"""BNS-specific behaviour: the dataset, IPC → BNS translation, the converter,
the incident-date switch, and rate limiting."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.services.fallback_store import keyword_search
from apps.api.services.jurisdiction import detect_jurisdiction, ipc_conversions, quick_detect
from apps.api.services.law_catalog import (
    all_laws,
    bns_to_ipc,
    conversion_rows,
    get_law,
    ipc_to_bns,
    section_key,
)
from apps.api.services.prompts import applicable_code, build_user_prompt
from apps.api.services.rate_limit import RateLimiter
from apps.api.services.retrieval import RetrievedLaw, retrieve_laws
from apps.api.services.validation import validate_and_clean
from tests.conftest import llm_analysis

client = TestClient(app)


# ── Dataset integrity ────────────────────────


def test_every_section_is_complete_and_round_trips_its_label() -> None:
    laws = all_laws()
    assert len(laws) >= 40
    for sid, law in laws.items():
        assert law.full_text and law.title and law.keywords and law.max_punishment, sid
        assert section_key(law.label) == law.label, sid
        assert law.domain in {"criminal", "traffic_criminal", "domestic", "cyber"}, sid


def test_struck_down_and_repealed_sections_are_not_citable() -> None:
    laws = all_laws()
    assert "IT_66A" not in laws  # struck down in Shreya Singhal (2015)
    assert not any(law.act == "IPC" for law in laws.values())


def test_hit_and_run_section_is_marked_not_in_force() -> None:
    hit_and_run, negligence = get_law("BNS 106(2)"), get_law("BNS 106(1)")
    assert hit_and_run is not None and hit_and_run.in_force is False
    assert negligence is not None and negligence.in_force is True


def test_every_conversion_row_points_at_a_real_section_when_linked() -> None:
    laws = all_laws()
    rows = conversion_rows()
    assert len(rows) >= 90
    for row in rows:
        assert row["ipc"] or row["bns"]
        if row["section_id"]:
            assert row["section_id"] in laws


# ── Parsing and conversion ───────────────────


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ("BNS 106(1)", "BNS 106(1)"),
        ("Section 106 (1) of the Bharatiya Nyaya Sanhita, 2023", "BNS 106(1)"),
        ("ipc_304a", "IPC 304A"),
        ("s. 420 IPC", "IPC 420"),
        ("Section 66C of the IT Act", "IT 66C"),
        ("Motor Vehicles Act 184", "MVA 184"),
        ("BNS 125 (b)", "BNS 125(b)"),
        ("nothing here", None),
    ],
)
def test_section_key_normalises_citations(raw: str, key: str | None) -> None:
    assert section_key(raw) == key


def test_the_word_it_is_not_read_as_the_it_act() -> None:
    assert section_key("as it was charged under section 420") is None


def test_ipc_to_bns_and_back() -> None:
    assert [r["bns"] for r in ipc_to_bns("420")] == ["318(4)"]
    assert [r["bns"] for r in ipc_to_bns("IPC 304A")] == ["106(1)"]
    assert ipc_to_bns("377")[0]["bns"] is None
    assert "304A" in {r["ipc"] for r in bns_to_ipc("106")}


# ── Detection and retrieval ──────────────────


def test_old_ipc_reference_in_the_narrative_is_translated() -> None:
    text = "The police registered an FIR under IPC 420 and IPC 406 against the builder."
    assert ipc_conversions(text) == ["IPC 420 → BNS 318(4)", "IPC 406 → BNS 316(2)"]
    labels = [b["label"] for b in quick_detect(text)]
    assert labels[:2] == ["BNS 316(2)", "BNS 318(4)"]


async def test_explicit_reference_is_always_retrieved() -> None:
    text = "My landlord kept my deposit. The FIR was filed under section 406 of the IPC."
    j = await detect_jurisdiction(text)
    assert j.explicit_sections == ["BNS_316(2)"]
    laws, _ = await retrieve_laws(
        "unrelated words only", domains=None, must_include=j.explicit_sections
    )
    assert [law.section_id for law in laws] == ["BNS_316(2)"]


def test_whole_word_matching_avoids_false_positives() -> None:
    assert keyword_search("We bought grapes and drapes at the market today.") == []


def test_death_sections_need_a_death() -> None:
    injured = keyword_search("A speeding car hit a pedestrian; it was a hit and run.")
    assert not any(law.section_id.startswith("BNS_106") for law in injured)
    fatal = keyword_search("A speeding car hit a pedestrian who died; the driver did not stop.")
    assert "BNS_106(1)" in {law.section_id for law in fatal}


# ── Validation ───────────────────────────────


def _ctx(section_id: str) -> RetrievedLaw:
    law = all_laws()[section_id]
    return RetrievedLaw.from_record(law, 0.7)


def test_ipc_citation_of_a_retrieved_section_is_corrected() -> None:
    laws = [{"section": "IPC 304A", "title": "", "explanation": "e", "applies_because": "a"}]
    cleaned, meta = validate_and_clean(llm_analysis(laws=laws), [_ctx("BNS_106(1)")])
    assert meta["hallucinated_count"] == 0
    law = cleaned["laws"][0]
    assert law["section"] == "BNS 106(1)"
    assert law["cited_as"] == "IPC 304A"
    assert law["title"] == "Causing death by negligence"
    assert law["max_punishment"].startswith("5 years")


def test_unambiguous_bare_section_and_clause_are_accepted() -> None:
    laws = [
        {"section": "Section 125(b) BNS", "title": "t", "explanation": "e", "applies_because": "a"},
        {"section": "BNS 106", "title": "t", "explanation": "e", "applies_because": "a"},
    ]
    cleaned, meta = validate_and_clean(
        llm_analysis(laws=laws), [_ctx("BNS_125"), _ctx("BNS_106(1)")]
    )
    assert [law["section"] for law in cleaned["laws"]] == ["BNS 125", "BNS 106(1)"]
    assert meta["hallucinated_count"] == 0


def test_duplicate_citations_collapse_to_one() -> None:
    laws = [
        {"section": "BNS 281", "title": "t", "explanation": "e", "applies_because": "a"},
        {"section": "IPC 279", "title": "t", "explanation": "e", "applies_because": "a"},
    ]
    cleaned, _ = validate_and_clean(llm_analysis(laws=laws), [_ctx("BNS_281")])
    assert len(cleaned["laws"]) == 1


# ── Incident date ────────────────────────────


def test_applicable_code_switches_on_1_july_2024() -> None:
    assert applicable_code(None) == "BNS"
    assert applicable_code(date(2024, 6, 30)) == "IPC"
    assert applicable_code(date(2024, 7, 1)) == "BNS"


def test_prompt_marks_old_incidents_and_unenforced_sections() -> None:
    prompt = build_user_prompt(
        "text", "Pune", ["traffic_criminal"], [_ctx("BNS_106(2)")], date(2023, 5, 1)
    )
    assert "IPC (incident on 2023-05-01" in prompt
    assert "NOT IN FORCE" in prompt


def test_future_incident_date_is_rejected() -> None:
    res = client.post(
        "/analyze-case",
        json={
            "case_text": "A speeding car hit a pedestrian near the bus stop and the driver fled the scene.",
            "incident_date": "2999-01-01",
        },
    )
    assert res.status_code == 400


# ── Lookup endpoints ─────────────────────────


def test_convert_endpoint_ipc_to_bns() -> None:
    res = client.get("/convert", params={"section": "IPC 420"})
    assert res.status_code == 200
    body = res.json()
    assert body["direction"] == "ipc_to_bns"
    assert body["matches"][0]["bns"] == "318(4)"
    assert body["laws"][0]["label"] == "BNS 318(4)"


def test_convert_endpoint_bns_to_ipc() -> None:
    body = client.get("/convert", params={"section": "106", "from": "bns"}).json()
    assert {m["ipc"] for m in body["matches"]} >= {"304A"}


def test_law_map_and_laws_endpoints() -> None:
    assert len(client.get("/law-map").json()) >= 90
    cyber = client.get("/laws", params={"act": "IT"}).json()
    assert {law["label"] for law in cyber} >= {"IT 66", "IT 66C", "IT 66D"}
    assert client.get("/laws/BNS 85").json()["replaces"] == "IPC 498A"
    assert client.get("/laws/IPC 999").status_code == 404


# ── Rate limiting ────────────────────────────


async def test_rate_limiter_blocks_after_the_limit_and_resets() -> None:
    limiter = RateLimiter(limit_per_hour=2)
    assert (await limiter.hit("1.2.3.4", now=0)).allowed
    assert (await limiter.hit("1.2.3.4", now=10)).allowed
    blocked = await limiter.hit("1.2.3.4", now=20)
    assert not blocked.allowed and blocked.retry_after == 3580
    assert (await limiter.hit("5.6.7.8", now=20)).allowed  # other clients unaffected
    assert (await limiter.hit("1.2.3.4", now=3600)).allowed  # new window


async def test_rate_limit_zero_disables_it() -> None:
    limiter = RateLimiter(limit_per_hour=0)
    for _ in range(50):
        assert (await limiter.hit("1.2.3.4")).allowed


async def test_analyze_returns_429_when_over_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api.config import get_settings
    from apps.api.services import rate_limit

    monkeypatch.setattr(get_settings(), "rate_limit_per_hour", 1)
    monkeypatch.setattr(rate_limit, "_memory_limiters", {})
    # Use up the single allowed request for the test client's address.
    await rate_limit.get_rate_limiter(1, None).hit("testclient")

    res = client.post(
        "/analyze-case",
        json={
            "case_text": "A speeding car hit a pedestrian near the bus stop and the driver fled."
        },
    )
    assert res.status_code == 429
    assert res.json()["detail"]["error"] == "RATE_LIMITED"
    assert int(res.headers["Retry-After"]) > 0
