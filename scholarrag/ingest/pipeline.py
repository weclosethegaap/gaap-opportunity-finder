"""Phase 1 orchestration: sheet -> cards + fetched pages -> data/corpus/documents.jsonl."""

from __future__ import annotations

import csv
import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from scholarrag.config import IngestConfig
from scholarrag.documents import Document, make_doc_id, write_jsonl
from scholarrag.ingest.cards import (
    Opportunity,
    base_metadata,
    card_document,
    normalize_url,
    read_opportunities,
)
from scholarrag.ingest.clean import html_to_text
from scholarrag.ingest.fetcher import FetchResult, PoliteFetcher
from scholarrag.ingest.links import is_child_page, pick_relevant_links

log = logging.getLogger(__name__)

DEAD_LINK_FIELDS = ["opportunity", "sheet_row", "link", "reason", "http_status", "final_url", "checked_at"]
BLOCKED_FIELDS = ["opportunity", "sheet_row", "url", "checked_at"]


@dataclass
class OpportunityOutcome:
    opp: Opportunity
    pages: list[Document] = field(default_factory=list)
    dead: dict | None = None
    blocked: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # thin pages, non-HTML, etc.
    subpage_failures: int = 0


@dataclass
class IngestReport:
    documents: list[Document]
    n_rows_active: int
    n_discontinued: int
    duplicate_names: list[str]
    dead_links: list[dict]
    robots_blocked: list[dict]
    notes: dict[str, list[str]]
    fetch_stats: dict
    subpage_failures: int


def _page_document(opp: Opportunity, res: FetchResult, text: str, title: str,
                   method: str, rank: int, root_url: str) -> Document:
    url = res.final_url or res.url
    fetch_date = (res.fetched_at or datetime.now(timezone.utc).isoformat())[:10]
    meta = base_metadata(opp) | {
        "doc_kind": "page",
        "source_url": url,
        "requested_url": res.url,
        "fetch_date": fetch_date,
        "title": title,
        "extractor": method,
        "page_rank": rank,  # 0 = the sheet's link, 1..5 = followed sub-pages
        # False for same-site pages outside the sheet link's path (may describe a
        # sibling program on the same site, e.g. another QuestBridge program).
        "under_sheet_path": rank == 0 or is_child_page(url, root_url),
    }
    return Document(doc_id=make_doc_id(opp.name, "page", url), text=text, metadata=meta)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def process_opportunity(opp: Opportunity, fetcher: PoliteFetcher, cfg: IngestConfig) -> OpportunityOutcome:
    out = OpportunityOutcome(opp=opp)
    url = normalize_url(opp.link)
    if url is None:
        out.dead = {"opportunity": opp.name, "sheet_row": opp.row_number, "link": opp.link,
                    "reason": "missing_or_invalid_url", "http_status": "", "final_url": "",
                    "checked_at": _now()}
        return out

    root = fetcher.fetch(url)
    if root.blocked_by_robots:
        out.blocked.append({"opportunity": opp.name, "sheet_row": opp.row_number,
                            "url": url, "checked_at": _now()})
        return out
    if not root.ok:
        if root.is_dead:
            out.dead = {"opportunity": opp.name, "sheet_row": opp.row_number, "link": opp.link,
                        "reason": root.error, "http_status": root.status or "",
                        "final_url": root.final_url or "", "checked_at": _now()}
        else:
            out.notes.append(f"{url}: {root.error}")
        return out

    seen_text: set[str] = set()

    def add_page(res: FetchResult, rank: int) -> None:
        cleaned = html_to_text(res.html or "", res.final_url or res.url, cfg.min_text_chars)
        if len(cleaned.text) < cfg.min_text_chars:
            out.notes.append(f"thin_content ({len(cleaned.text)} chars): {res.final_url or res.url}")
            return
        h = hashlib.sha1(cleaned.text.encode()).hexdigest()
        if h in seen_text:
            return
        seen_text.add(h)
        out.pages.append(_page_document(opp, res, cleaned.text, cleaned.title, cleaned.method,
                                        rank, root.final_url or url))

    add_page(root, 0)

    seen_urls = {root.url, root.final_url}
    rank = 0
    for cand in pick_relevant_links(root.html or "", root.final_url or url, cfg.max_subpages * 2):
        if rank >= cfg.max_subpages:
            break
        if cand.url in seen_urls:
            continue
        seen_urls.add(cand.url)
        sub = fetcher.fetch(cand.url)
        if sub.blocked_by_robots:
            out.blocked.append({"opportunity": opp.name, "sheet_row": opp.row_number,
                                "url": cand.url, "checked_at": _now()})
            continue
        if not sub.ok:
            out.subpage_failures += 1
            continue
        if sub.final_url and sub.final_url in seen_urls and sub.final_url != cand.url:
            continue  # redirected back to a page we already have
        seen_urls.add(sub.final_url)
        rank += 1
        add_page(sub, rank)
    return out


def _write_csv(rows: list[dict], fields: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run_ingest(cfg: IngestConfig, fetcher: PoliteFetcher | None = None,
               limit: int | None = None, today: date | None = None) -> IngestReport:
    sheet = read_opportunities(cfg.csv_path)
    opps = sheet.opportunities[:limit] if limit else sheet.opportunities
    fetch_date = (today or date.today()).isoformat()
    owns_fetcher = fetcher is None
    fetcher = fetcher or PoliteFetcher(
        cache_dir=cfg.raw_dir, user_agent=cfg.user_agent, min_delay=cfg.min_delay_s,
        timeout=cfg.timeout_s, max_redirects=cfg.max_redirects, max_bytes=cfg.max_bytes,
        offline=cfg.offline,
    )

    cards = [card_document(o, fetch_date, cfg.include_notes) for o in opps]
    outcomes: list[OpportunityOutcome] = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
            futures = {pool.submit(process_opportunity, o, fetcher, cfg): o for o in opps}
            for i, fut in enumerate(as_completed(futures), start=1):
                o = futures[fut]
                try:
                    res = fut.result()
                except Exception as e:  # never let one site kill the run
                    log.exception("Failed on %s", o.name)
                    res = OpportunityOutcome(opp=o, notes=[f"internal_error: {e}"])
                outcomes.append(res)
                status = "DEAD" if res.dead else ("BLOCKED" if res.blocked and not res.pages else f"{len(res.pages)} page(s)")
                log.info("[%d/%d] %s: %s", i, len(opps), o.name, status)
    finally:
        if owns_fetcher:
            fetcher.close()

    order = {o.name: i for i, o in enumerate(opps)}
    outcomes.sort(key=lambda r: order[r.opp.name])
    pages = [p for r in outcomes for p in sorted(r.pages, key=lambda d: d.metadata["page_rank"])]
    documents = cards + pages
    documents.sort(key=lambda d: (order[d.opportunity], d.metadata["doc_kind"] != "card",
                                  d.metadata.get("page_rank", -1)))

    dead = [r.dead for r in outcomes if r.dead]
    blocked = [b for r in outcomes for b in r.blocked]
    write_jsonl(documents, cfg.corpus_path)
    _write_csv(dead, DEAD_LINK_FIELDS, cfg.dead_links_path)
    _write_csv(blocked, BLOCKED_FIELDS, cfg.robots_blocked_path)

    return IngestReport(
        documents=documents,
        n_rows_active=len(opps),
        n_discontinued=len(sheet.discontinued),
        duplicate_names=sheet.duplicate_names,
        dead_links=dead,
        robots_blocked=blocked,
        notes={r.opp.name: r.notes for r in outcomes if r.notes},
        fetch_stats=dict(fetcher.stats),
        subpage_failures=sum(r.subpage_failures for r in outcomes),
    )
