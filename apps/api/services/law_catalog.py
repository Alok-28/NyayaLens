"""
Law catalog: the single source of truth for every section NyayaLens knows.

Loads two bundled files once:

* ``packages/legal-data/laws.json``: the sections that can be retrieved and
  cited (BNS first, plus the IT Act, Motor Vehicles Act and DV Act).
* ``packages/legal-data/ipc_bns_map.json``: the IPC to BNS correspondence
  table used by the converter and to translate old IPC references.

Also provides ``section_key``, which turns the many ways a section can be
written ("Section 106 (1) BNS", "BNS_106(1)", "s. 420 IPC") into one canonical
label such as ``"BNS 106(1)"``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger("nyayalens.catalog")

DATA_DIR = Path(__file__).resolve().parents[3] / "packages" / "legal-data"
LAWS_FILE = DATA_DIR / "laws.json"
MAP_FILE = DATA_DIR / "ipc_bns_map.json"

KNOWN_ACTS = ("BNS", "IPC", "IT", "MVA", "PWDVA")

ACT_NAMES: dict[str, str] = {
    "BNS": "Bharatiya Nyaya Sanhita, 2023",
    "IPC": "Indian Penal Code, 1860 (repealed)",
    "IT": "Information Technology Act, 2000",
    "MVA": "Motor Vehicles Act, 1988",
    "PWDVA": "Protection of Women from Domestic Violence Act, 2005",
}

# Long act names → short codes, applied before parsing.
_ACT_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"bharatiya\s+nyaya\s+sanhita(,?\s*2023)?", re.I), "BNS"),
    (re.compile(r"indian\s+penal\s+code(,?\s*1860)?", re.I), "IPC"),
    (re.compile(r"information\s+technology\s+act(,?\s*2000)?", re.I), "IT"),
    (re.compile(r"\bit\s+act\b", re.I), "IT"),
    (re.compile(r"motor\s+vehicles?\s+act(,?\s*1988)?", re.I), "MVA"),
    (re.compile(r"\bmv\s+act\b", re.I), "MVA"),
    (re.compile(r"domestic\s+violence\s+act(,?\s*2005)?", re.I), "PWDVA"),
    (re.compile(r"\bdv\s+act\b", re.I), "PWDVA"),
]
# "IT" must be upper case so the English word "it" is never read as the IT Act.
_ACT_RE = re.compile(r"\b((?i:BNS|IPC|MVA|MV|PWDVA)|IT)\b")
_NUM_RE = re.compile(r"(\d{1,3}[A-Z]{0,2})\s*(\(\s*\d+\s*\))?\s*(\(\s*[a-z]\s*\))?", re.I)

# Words that signal a death occurred. Death-only sections need one of them.
DEATH_SIGNALS = (
    "died",
    "dead",
    "death",
    "killed",
    "fatal",
    "succumbed",
    "passed away",
    "lost his life",
    "lost her life",
)


# ──────────────────────────────────────────────
# Records
# ──────────────────────────────────────────────


@dataclass
class LawRecord:
    """One citable section."""

    section_id: str
    act: str
    section_number: str
    title: str
    full_text: str
    simplified: str
    domain: str
    max_punishment: str = ""
    bailable: bool = False
    cognizable: bool = False
    keywords: list[str] = field(default_factory=list)
    replaces: str = ""
    in_force: bool = True
    change_note: str = ""
    requires_any: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.act} {self.section_number}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "label": self.label,
            "act": self.act,
            "act_name": ACT_NAMES.get(self.act, self.act),
            "number": self.section_number,
            "title": self.title,
            "full_text": self.full_text,
            "simplified": self.simplified,
            "domain": self.domain,
            "max_punishment": self.max_punishment,
            "bailable": self.bailable,
            "cognizable": self.cognizable,
            "replaces": self.replaces,
            "in_force": self.in_force,
            "change_note": self.change_note,
        }


# Sections that only make sense when someone died.
_DEATH_ONLY = {"BNS_106(1)", "BNS_106(2)", "BNS_103(1)", "BNS_105", "BNS_80"}


def _record_from_json(raw: dict[str, Any]) -> LawRecord:
    section_id = raw["section_id"]
    return LawRecord(
        section_id=section_id,
        act=raw["act"],
        section_number=raw["number"],
        title=raw["title"],
        full_text=raw["full_text"],
        simplified=raw.get("simplified", ""),
        domain=raw["domain"],
        max_punishment=raw.get("max_punishment", ""),
        bailable=bool(raw.get("bailable", False)),
        cognizable=bool(raw.get("cognizable", False)),
        keywords=[k.lower() for k in raw.get("keywords", [])],
        replaces=raw.get("replaces", ""),
        in_force=bool(raw.get("in_force", True)),
        change_note=raw.get("change_note", ""),
        requires_any=list(DEATH_SIGNALS) if section_id in _DEATH_ONLY else [],
    )


@lru_cache(maxsize=1)
def all_laws() -> dict[str, LawRecord]:
    """Every citable section, keyed by section_id (``BNS_106(1)``)."""
    with open(LAWS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    laws = {raw["section_id"]: _record_from_json(raw) for raw in data}
    for law in laws.values():
        if section_key(law.label) != law.label:
            raise ValueError(f"laws.json: {law.section_id} does not round-trip its label")
    logger.info("Loaded %d law sections from %s", len(laws), LAWS_FILE.name)
    return laws


@lru_cache(maxsize=1)
def conversion_rows() -> list[dict[str, Any]]:
    """IPC ↔ BNS rows, each annotated with whether the BNS side is citable here."""
    with open(MAP_FILE, encoding="utf-8") as f:
        rows: list[dict[str, Any]] = json.load(f)["rows"]
    by_label = labels()
    out = []
    for row in rows:
        bns = row.get("bns")
        first = bns.split(",")[0].strip() if bns else None
        law = by_label.get(f"BNS {first}") if first else None
        if law is None and first:
            # "125(a)" → the dataset holds "125" with both clauses.
            base = re.sub(r"\([a-z]\)$", "", first)
            law = by_label.get(f"BNS {base}")
        out.append(
            {**row, "note": row.get("note", ""), "section_id": law.section_id if law else None}
        )
    return out


@lru_cache(maxsize=1)
def labels() -> dict[str, LawRecord]:
    """Canonical label (``"BNS 106(1)"``) → record."""
    return {law.label: law for law in all_laws().values()}


def get_law(section_id_or_label: str) -> LawRecord | None:
    """Find a section by id or by any spelling of its label."""
    laws = all_laws()
    if section_id_or_label in laws:
        return laws[section_id_or_label]
    key = section_key(section_id_or_label)
    return labels().get(key) if key else None


# ──────────────────────────────────────────────
# Parsing and conversion
# ──────────────────────────────────────────────


def section_key(raw: str, default_act: str | None = None) -> str | None:
    """
    Canonical ``"ACT NUMBER"`` label for a section reference, or None.

    >>> section_key("Section 106 (1) of the Bharatiya Nyaya Sanhita")
    'BNS 106(1)'
    >>> section_key("ipc_304a")
    'IPC 304A'
    """
    if not raw:
        return None
    text = raw.replace("_", " ")
    for pattern, short in _ACT_ALIASES:
        text = pattern.sub(f" {short} ", text)

    act_match = _ACT_RE.search(text)
    act = act_match.group(1).upper() if act_match else default_act
    if act == "MV":
        act = "MVA"
    if not act:
        return None

    # Look for the number outside the act token itself.
    remainder = text[: act_match.start()] + " " + text[act_match.end() :] if act_match else text
    remainder = re.sub(r"\b(sections?|sec|s)\b\.?", " ", remainder, flags=re.I)
    num_match = _NUM_RE.search(remainder)
    if not num_match:
        return None
    base = num_match.group(1).upper()
    sub = re.sub(r"\s", "", num_match.group(2) or "")
    clause = re.sub(r"\s", "", num_match.group(3) or "").lower()
    return f"{act} {base}{sub}{clause}"


def ipc_to_bns(ipc_number: str) -> list[dict[str, Any]]:
    """Rows whose IPC side matches (``"420"`` or ``"IPC 420"``)."""
    key = section_key(ipc_number, default_act="IPC")
    if not key or not key.startswith("IPC "):
        return []
    num = key.split(" ", 1)[1]
    return [r for r in conversion_rows() if (r.get("ipc") or "").upper() == num]


def bns_to_ipc(bns_number: str) -> list[dict[str, Any]]:
    """Rows whose BNS side matches; ``"106"`` also matches ``"106(1)"``."""
    key = section_key(bns_number, default_act="BNS")
    if not key or not key.startswith("BNS "):
        return []
    num = key.split(" ", 1)[1]
    hits = []
    for r in conversion_rows():
        parts = [p.strip() for p in (r.get("bns") or "").split(",") if p.strip()]
        if num in parts or any(p.split("(")[0] == num for p in parts):
            hits.append(r)
    return hits


def bns_law_for_ipc(ipc_number: str) -> LawRecord | None:
    """The citable BNS record for an old IPC section, if the dataset has it."""
    for row in ipc_to_bns(ipc_number):
        if row.get("section_id"):
            return all_laws()[row["section_id"]]
    return None


def keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Whole-word, case-insensitive pattern (so 'rape' never matches 'grape')."""
    return _keyword_pattern_cached(keyword.lower())


@lru_cache(maxsize=2048)
def _keyword_pattern_cached(keyword: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])", re.I)


def mentions_any(text: str, words: list[str] | tuple[str, ...]) -> bool:
    return any(keyword_pattern(w).search(text) for w in words)
