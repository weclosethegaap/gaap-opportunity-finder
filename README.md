# ScholarRAG

Retrieval-augmented advising assistant for **GAAP** (International Girls' Ambition &
Achievement Program), which helps girls ages 13 to 17 find scholarships, fellowships,
internships, summer programs and contests.

> Status: **Phase 1 (corpus)** done. Full architecture, eval and latency tables arrive in Phase 6.

## Setup

Python 3.11.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

`requirements.lock` pins the exact versions the tests were run with.

## Phase 1: build the corpus

1. Export the GAAP Opportunities Sheet to `data/opportunities.csv` with the columns
   `Opportunity, Type, Field, Who can apply, Where, Cost, What you get, Usual deadline, Link, Status, Notes`.
2. Run `make ingest` (or `python -m scholarrag.ingest`). `make ingest-sample` runs on the 6-row sample sheet.

What it does:

- Each row becomes a **card** document. Rows with Status `Discontinued` are skipped.
- It fetches each row's Link plus up to 5 same-site pages that look relevant (eligibility, FAQ,
  apply, deadlines, competition/program pages), with:
  - robots.txt obeyed per RFC 9309 (crawl-delay too),
  - at most 1 request per second per domain, never two at once to the same domain,
  - a clear user agent (`SCHOLARRAG_USER_AGENT`, or set `SCHOLARRAG_CONTACT` to add a contact URL to the default),
  - raw HTML cached in `data/raw/`; a cached URL is never fetched again (delete the files to refresh).
- HTML becomes text with trafilatura, falling back to readability-lxml.
- Outputs:
  - `data/corpus/documents.jsonl`: one document per line with metadata (opportunity, type, field,
    where, cost, source_url, fetch_date, doc_kind, page_rank, under_sheet_path, ...)
  - `data/corpus/stats.json` plus a printed table: documents, chunks, tokens
  - `data/dead_links.csv`: broken sheet links (HTTP 4xx/5xx, DNS/connection errors, timeouts,
    empty/invalid links), with the sheet row number so they can be fixed. A 403 can mean bot
    protection, not a dead page: check those by hand.
  - `data/robots_blocked.csv`: URLs robots.txt told us not to fetch (their cards are still indexed)

Flags: `--limit N` (trial run), `--offline` (cache only), `--workers N`, `-v`.

Token counts use the embedding model's tokenizer (`BAAI/bge-small-en-v1.5`).

## Tests

```bash
make test
```

The tests never touch the network: HTTP goes through `httpx.MockTransport`, and the rate limiter uses a fake clock.
