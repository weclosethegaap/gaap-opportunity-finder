"""CLI: python -m scholarrag.ingest [--csv data/opportunities.csv] [--limit N] [--offline]"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

from scholarrag.chunking import chunk_documents
from scholarrag.config import ChunkConfig, IngestConfig
from scholarrag.ingest.pipeline import run_ingest
from scholarrag.stats import corpus_stats, format_stats
from scholarrag.tokenization import get_tokenizer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the ScholarRAG corpus from the GAAP sheet export.")
    ap.add_argument("--csv", type=Path, help="Path to the sheet export (default data/opportunities.csv)")
    ap.add_argument("--limit", type=int, help="Only process the first N active rows (for trial runs)")
    ap.add_argument("--workers", type=int, help="Parallel opportunities (different domains run in parallel)")
    ap.add_argument("--offline", action="store_true", help="Use cached HTML only; no network")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    # Third-party libraries (httpx inside huggingface_hub) reset their own logger levels,
    # so filter at the handler: only WARNING+ from them reaches the console.
    noisy = ("httpx", "httpcore", "huggingface_hub", "transformers", "trafilatura")

    def _quiet(record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or not record.name.startswith(noisy) or args.verbose

    for h in logging.getLogger().handlers:
        h.addFilter(_quiet)
    if not args.verbose:
        logging.getLogger("trafilatura").setLevel(logging.ERROR)

    cfg = IngestConfig()
    overrides = {}
    if args.csv:
        overrides["csv_path"] = args.csv
    if args.workers:
        overrides["max_workers"] = args.workers
    if args.offline:
        overrides["offline"] = True
    cfg = dataclasses.replace(cfg, **overrides)

    if not cfg.csv_path.exists():
        print(f"CSV not found: {cfg.csv_path}. Export the GAAP Opportunities Sheet there.", file=sys.stderr)
        return 2

    logging.info("User-Agent: %s", cfg.user_agent)
    report = run_ingest(cfg, limit=args.limit)

    ccfg = ChunkConfig()
    tok = get_tokenizer(ccfg.tokenizer_name)
    chunks = chunk_documents(report.documents, tok, ccfg.chunk_size, ccfg.overlap)
    stats = corpus_stats(report.documents, chunks, tok)
    stats["ingest"] = {
        "rows_active": report.n_rows_active,
        "rows_discontinued_skipped": report.n_discontinued,
        "duplicate_names": report.duplicate_names,
        "dead_links": len(report.dead_links),
        "robots_blocked_urls": len(report.robots_blocked),
        "subpage_failures": report.subpage_failures,
        "fetch": report.fetch_stats,
        "notes": report.notes,
    }
    cfg.stats_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print(format_stats(stats, {
        "Rows skipped (Discontinued)": report.n_discontinued,
        "Dead sheet links": f"{len(report.dead_links)} -> {cfg.dead_links_path.name}",
        "URLs blocked by robots.txt": f"{len(report.robots_blocked)} -> {cfg.robots_blocked_path.name}",
        "Fetches (network / cache)": f'{report.fetch_stats["network_fetches"]} / {report.fetch_stats["cache_hits"]}',
    }))
    if report.duplicate_names:
        print(f"\nDuplicate names in sheet: {report.duplicate_names}")
    if stats["opportunities_without_web_pages"]:
        print("\nNo web text (card only):", ", ".join(stats["opportunities_without_web_pages"]))
    print(f"\nWrote {cfg.corpus_path} and {cfg.stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
