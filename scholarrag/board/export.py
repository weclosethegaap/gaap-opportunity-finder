"""Build the free opportunity board's data from the GAAP sheet export.

  python -m scholarrag.board.export                       # data/opportunities.csv
  python -m scholarrag.board.export --csv data/sample_opportunities.csv --sample

Writes:
  site/data/opportunities.json   what the search page loads (public)
  OPPORTUNITIES.md               a GitHub-style table of every opportunity (public)

The sheet's Notes column is never exported (it may hold internal comments), and rows with
Status "Discontinued" are skipped. Age and grade limits are parsed from "Who can apply" so the
page can filter by them in the browser. Link-check results already in the JSON are kept.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

from scholarrag.config import ROOT
from scholarrag.filters import parse_eligibility
from scholarrag.ingest.cards import Opportunity, normalize_url, read_opportunities

SITE_JSON = ROOT / "site" / "data" / "opportunities.json"
TABLE_MD = ROOT / "OPPORTUNITIES.md"

_FREE = re.compile(r"\b(free|no cost|no fees?|fully[- ]funded|tuition[- ]free)\b|\$0\b", re.I)
_NOT_FREE = re.compile(r"\bnot free\b", re.I)
_ONLINE = re.compile(r"\b(online|virtual|remote)\b", re.I)
_WORLD = re.compile(r"\b(worldwide|global|international|anywhere|any country|all countries)\b", re.I)
_CLOSED = re.compile(r"\bclosed\b", re.I)

PUBLIC_FIELDS = ("name", "type", "field", "who_can_apply", "where", "cost", "what_you_get",
                 "usual_deadline", "status")


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "opportunity"


def to_record(opp: Opportunity) -> dict:
    e = parse_eligibility(opp.who_can_apply)
    rec = {k: getattr(opp, k) for k in PUBLIC_FIELDS}
    rec.update(
        link=normalize_url(opp.link) or "",
        closed=bool(_CLOSED.search(opp.status)),
        is_free=bool(_FREE.search(opp.cost)) and not _NOT_FREE.search(opp.cost),
        is_online=bool(_ONLINE.search(opp.where)),
        is_worldwide=bool(_WORLD.search(opp.where)),
        min_age=e.min_age, max_age=e.max_age, min_grade=e.min_grade, max_grade=e.max_grade,
        link_check=None,
    )
    return rec


def build_board(opps: list[Opportunity], previous: dict | None = None, sample: bool = False,
                today: date | None = None) -> dict:
    prev_checks = {r.get("link"): r.get("link_check")
                   for r in (previous or {}).get("opportunities", []) if r.get("link_check")}
    records, seen = [], set()
    for opp in opps:
        rec = to_record(opp)
        rid = base = slugify(opp.name)
        n = 2
        while rid in seen:
            rid, n = f"{base}-{n}", n + 1
        seen.add(rid)
        rec = {"id": rid} | rec
        rec["link_check"] = prev_checks.get(rec["link"])
        records.append(rec)
    return {
        "generated_at": (today or date.today()).isoformat(),
        "sample": sample,
        "count": len(records),
        "types": sorted({r["type"] for r in records if r["type"]}),
        "fields": sorted({r["field"] for r in records if r["field"]}),
        "opportunities": records,
    }


def _cell(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def render_table(board: dict) -> str:
    lines = [
        "# GAAP opportunities",
        "",
        f"{board['count']} opportunities for girls ages 13 to 17. Updated {board['generated_at']}.",
        "Dates and rules change every year: always confirm on the official site.",
        "",
        "🔒 = closed for now · ⚠️ = official link looked broken at the last check · ✅ = free",
        "",
        "| Opportunity | Type | Field | Who can apply | Where | Cost | Usual deadline |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in board["opportunities"]:
        name = _cell(r["name"])
        link = r["link"]
        title = f"[{name}]({link})" if link else name
        marks = ("🔒 " if r["closed"] else "") + (
            "⚠️ " if (r.get("link_check") or {}).get("status") == "dead" else "")
        cost = _cell(r["cost"]) + (" ✅" if r["is_free"] else "")
        lines.append(f"| {marks}{title} | {_cell(r['type'])} | {_cell(r['field'])} | "
                     f"{_cell(r['who_can_apply'])} | {_cell(r['where'])} | {cost} | {_cell(r['usual_deadline'])} |")
    return "\n".join(lines) + "\n"


def write_board(board: dict, json_path: Path, md_path: Path | None) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = json_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(board, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(json_path)
    if md_path is not None:
        md_path.write_text(render_table(board), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=ROOT / "data" / "opportunities.csv")
    ap.add_argument("--out", type=Path, default=SITE_JSON)
    ap.add_argument("--md", type=Path, default=TABLE_MD)
    ap.add_argument("--sample", action="store_true", help="mark the data as a preview/sample")
    args = ap.parse_args(argv)
    if not args.csv.exists():
        print(f"{args.csv} not found. Export the GAAP Opportunities Sheet there (File > Download > CSV).",
              file=sys.stderr)
        return 2
    sheet = read_opportunities(args.csv)
    previous = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else None
    board = build_board(sheet.opportunities, previous, sample=args.sample)
    write_board(board, args.out, args.md)
    parsed = sum(r["min_age"] is not None or r["min_grade"] is not None for r in board["opportunities"])
    print(f"{board['count']} opportunities -> {args.out} and {args.md} "
          f"({len(sheet.discontinued)} discontinued skipped; age/grade limits read for {parsed}).")
    if sheet.duplicate_names:
        print(f"Duplicate names in the sheet: {sheet.duplicate_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
