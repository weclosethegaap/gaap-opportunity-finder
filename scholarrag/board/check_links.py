"""Weekly link check for the opportunity board. Free: runs on GitHub Actions, no AI.

  python -m scholarrag.board.check_links          # updates site/data/opportunities.json + OPPORTUNITIES.md

Works from the published JSON (not the sheet), so the sheet never has to be public. Every
official link is fetched fresh (no cache), politely: robots.txt is obeyed, one request per second
per site, with a clear user agent. Each link gets one status:
  ok       page loads (PDFs count)
  dead     404/410, DNS failure, connection refused or a redirect loop: shown on the board as ⚠️
  check    401/403/429/5xx or a timeout: often bot protection or a hiccup, so it's listed in the
           report for a person to look at but not flagged to students
  blocked  robots.txt asks bots not to fetch it: we don't
A markdown report of anything not "ok" is written for the GitHub issue.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from scholarrag.board.export import SITE_JSON, TABLE_MD, write_board
from scholarrag.config import ROOT, IngestConfig
from scholarrag.ingest.fetcher import FetchResult, PoliteFetcher

REPORT_MD = ROOT / "link_report.md"
DEAD_HTTP = {404, 410}


def classify(res: FetchResult) -> str:
    err = res.error or ""
    if res.blocked_by_robots:
        return "blocked"
    if res.ok or err.startswith("non_html") or err == "too_large":
        return "ok"  # the page exists (a PDF or a very large page still counts)
    if res.status in DEAD_HTTP or err.startswith("connection_error") or err == "too_many_redirects":
        return "dead"
    return "check"  # timeout, 401/403/429/5xx, site errors: needs a human look


def check_board(board: dict, fetcher: PoliteFetcher, workers: int = 8) -> dict[str, dict]:
    urls = sorted({r["link"] for r in board["opportunities"] if r.get("link")})
    now = datetime.now(timezone.utc).date().isoformat()

    def one(url: str) -> tuple[str, dict]:
        res = fetcher.fetch(url)
        return url, {"status": classify(res), "http_status": res.status, "error": res.error,
                     "final_url": res.final_url if res.final_url != url else None, "checked_at": now}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = dict(pool.map(one, urls))
    for r in board["opportunities"]:
        if r.get("link") in results:
            r["link_check"] = results[r["link"]]
    return results


def render_report(board: dict, results: dict[str, dict]) -> str:
    bad = [(r, results[r["link"]]) for r in board["opportunities"]
           if r.get("link") in results and results[r["link"]]["status"] != "ok"]
    counts = {s: sum(v["status"] == s for v in results.values()) for s in ("ok", "dead", "check", "blocked")}
    lines = [f"## Link check {datetime.now(timezone.utc).date().isoformat()}", "",
             f"{len(results)} links: {counts['ok']} ok, {counts['dead']} dead, {counts['check']} to check, "
             f"{counts['blocked']} blocked by robots.txt.", ""]
    if bad:
        lines += ["| Status | Opportunity | Link | Detail |", "|---|---|---|---|"]
        order = {"dead": 0, "check": 1, "blocked": 2}
        for r, v in sorted(bad, key=lambda x: (order[x[1]["status"]], x[0]["name"])):
            detail = f"HTTP {v['http_status']}" if v["http_status"] else (v["error"] or "")
            lines.append(f"| {v['status']} | {r['name']} | {r['link']} | {detail} |")
        lines += ["", "Fix dead links in the GAAP Opportunities Sheet, then re-export the board."]
    else:
        lines.append("All links look good.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, default=SITE_JSON)
    ap.add_argument("--md", type=Path, default=TABLE_MD)
    ap.add_argument("--report", type=Path, default=REPORT_MD)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if not args.json.exists():
        print(f"{args.json} not found; run `python -m scholarrag.board.export` first.", file=sys.stderr)
        return 2
    board = json.loads(args.json.read_text(encoding="utf-8"))
    cfg = IngestConfig()
    fetcher = PoliteFetcher(cache_dir=None, user_agent=cfg.user_agent, min_delay=cfg.min_delay_s,
                            timeout=cfg.timeout_s)
    try:
        results = check_board(board, fetcher, args.workers)
    finally:
        fetcher.close()
    write_board(board, args.json, args.md)
    report = render_report(board, results)
    args.report.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
