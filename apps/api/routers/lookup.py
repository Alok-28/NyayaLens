"""
Law lookup endpoints: the IPC ↔ BNS converter and the bundled section dataset.

GET /law-map         full IPC ↔ BNS correspondence table
GET /convert         look up one section in either direction
GET /laws            every citable section in the dataset
GET /laws/{section}  one section, by id or label ("BNS_318(4)", "BNS 318(4)")

All of these are served from bundled JSON, so they work without Groq,
Pinecone, Redis or PostgreSQL.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from apps.api.models.schemas import ConversionRow, ConvertResponse, LawRecordOut
from apps.api.services.law_catalog import (
    all_laws,
    bns_to_ipc,
    conversion_rows,
    get_law,
    ipc_to_bns,
    section_key,
)

router = APIRouter(tags=["Law lookup"])


@router.get("/law-map", response_model=list[ConversionRow], summary="IPC ↔ BNS table")
async def law_map() -> list[ConversionRow]:
    return [ConversionRow(**row) for row in conversion_rows()]


@router.get("/convert", response_model=ConvertResponse, summary="Convert IPC ↔ BNS")
async def convert(
    section: str = Query(..., min_length=1, max_length=40, examples=["420", "IPC 304A"]),
    source: Literal["ipc", "bns", "auto"] = Query(
        "auto", alias="from", description="Code the section number is in."
    ),
) -> ConvertResponse:
    """
    ``?section=420&from=ipc`` → BNS 318(4). ``?section=BNS 106`` → IPC 304A.
    With ``from=auto`` the code is read from the query ("IPC 420"), defaulting to IPC.
    """
    if source == "auto":
        key = section_key(section)
        source = "bns" if key and key.startswith("BNS ") else "ipc"

    rows = ipc_to_bns(section) if source == "ipc" else bns_to_ipc(section)
    catalog = all_laws()
    laws = [
        LawRecordOut(**catalog[r["section_id"]].to_dict())
        for r in rows
        if r.get("section_id") in catalog
    ]
    return ConvertResponse(
        query=section,
        direction="ipc_to_bns" if source == "ipc" else "bns_to_ipc",
        matches=[ConversionRow(**r) for r in rows],
        laws=list({law.section_id: law for law in laws}.values()),
    )


@router.get("/laws", response_model=list[LawRecordOut], summary="All citable sections")
async def list_laws(
    act: str | None = Query(None, description="Filter by act code: BNS, IT, MVA, PWDVA."),
    domain: str | None = Query(None),
) -> list[LawRecordOut]:
    laws = all_laws().values()
    return [
        LawRecordOut(**law.to_dict())
        for law in laws
        if (act is None or law.act == act.upper()) and (domain is None or law.domain == domain)
    ]


@router.get("/laws/{section}", response_model=LawRecordOut, summary="One section")
async def get_section(section: str) -> LawRecordOut:
    law = get_law(section)
    if law is None:
        raise HTTPException(status_code=404, detail=f"Section '{section}' is not in the dataset.")
    return LawRecordOut(**law.to_dict())
