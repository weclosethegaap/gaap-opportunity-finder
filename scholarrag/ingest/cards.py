"""Read the GAAP Opportunities Sheet export and turn each row into a structured card."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from scholarrag.documents import Document, make_doc_id

log = logging.getLogger(__name__)

# Sheet column -> attribute name
COLUMNS: dict[str, str] = {
    "Opportunity": "name",
    "Type": "type",
    "Field": "field",
    "Who can apply": "who_can_apply",
    "Where": "where",
    "Cost": "cost",
    "What you get": "what_you_get",
    "Usual deadline": "usual_deadline",
    "Link": "link",
    "Status": "status",
    "Notes": "notes",
}
REQUIRED = ("Opportunity", "Link")

# Order and labels used in the card text. Link and Status are handled separately.
CARD_FIELDS = [
    ("Type", "type"),
    ("Field", "field"),
    ("Who can apply", "who_can_apply"),
    ("Where", "where"),
    ("Cost", "cost"),
    ("What you get", "what_you_get"),
    ("Usual deadline", "usual_deadline"),
]


@dataclass
class Opportunity:
    name: str
    type: str = ""
    field: str = ""
    who_can_apply: str = ""
    where: str = ""
    cost: str = ""
    what_you_get: str = ""
    usual_deadline: str = ""
    link: str = ""
    status: str = ""
    notes: str = ""
    row_number: int = 0  # 1-based sheet row (header = row 1), for fixing the sheet

    @property
    def is_discontinued(self) -> bool:
        return self.status.strip().lower() == "discontinued"


@dataclass
class SheetReadResult:
    opportunities: list[Opportunity]
    discontinued: list[Opportunity]
    duplicate_names: list[str]


def normalize_url(raw: str) -> str | None:
    """Return a usable http(s) URL or None. Adds https:// to bare domains."""
    url = (raw or "").strip()
    if not url:
        return None
    if "://" not in url:
        url = "https://" + url
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.netloc or "." not in p.netloc:
        return None
    return url


def _normalize_header(h: str) -> str:
    return " ".join((h or "").replace("﻿", "").split()).lower()


def read_opportunities(path: Path) -> SheetReadResult:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header_map = {_normalize_header(h): h for h in (reader.fieldnames or [])}
        wanted = {_normalize_header(c): c for c in COLUMNS}
        missing = [c for c in REQUIRED if _normalize_header(c) not in header_map]
        if missing:
            raise ValueError(
                f"{path} is missing required column(s) {missing}. "
                f"Found: {reader.fieldnames}"
            )
        absent = [wanted[k] for k in wanted if k not in header_map]
        if absent:
            log.warning("CSV has no column(s) %s; they will be blank", absent)

        active: list[Opportunity] = []
        discontinued: list[Opportunity] = []
        seen: dict[str, int] = {}
        dupes: list[str] = []
        for i, row in enumerate(reader, start=2):
            values = {}
            for norm, col in wanted.items():
                src = header_map.get(norm)
                values[COLUMNS[col]] = " ".join((row.get(src) or "").split()) if src else ""
            if not values["name"]:
                continue  # blank / spacer row
            opp = Opportunity(**values, row_number=i)
            if opp.is_discontinued:
                discontinued.append(opp)
                continue
            key = opp.name.casefold()
            if key in seen:
                dupes.append(opp.name)
                log.warning("Duplicate opportunity name %r (rows %d and %d)", opp.name, seen[key], i)
            seen.setdefault(key, i)
            active.append(opp)
    return SheetReadResult(active, discontinued, dupes)


def card_text(opp: Opportunity, include_notes: bool = True) -> str:
    lines = [f"Opportunity: {opp.name}"]
    for label, attr in CARD_FIELDS:
        value = getattr(opp, attr)
        if value:
            lines.append(f"{label}: {value}")
    if opp.status:
        lines.append(f"Status: {opp.status}")
    if include_notes and opp.notes:
        lines.append(f"Notes: {opp.notes}")
    if opp.link:
        lines.append(f"Official link: {opp.link}")
    return "\n".join(lines)


def base_metadata(opp: Opportunity) -> dict:
    """Metadata every document and chunk for this opportunity carries (used for filters too)."""
    return {
        "opportunity": opp.name,
        "type": opp.type,
        "field": opp.field,
        "who_can_apply": opp.who_can_apply,
        "where": opp.where,
        "cost": opp.cost,
        "usual_deadline": opp.usual_deadline,
        "status": opp.status,
        "official_link": opp.link,
    }


def card_document(opp: Opportunity, fetch_date: str, include_notes: bool = True) -> Document:
    url = normalize_url(opp.link) or opp.link
    meta = base_metadata(opp) | {
        "doc_kind": "card",
        "source_url": url,
        "fetch_date": fetch_date,
        "title": opp.name,
        "sheet_row": opp.row_number,
    }
    return Document(
        doc_id=make_doc_id(opp.name, "card", url),
        text=card_text(opp, include_notes),
        metadata=meta,
    )
