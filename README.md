# ScholarRAG

Retrieval-augmented advising assistant for **GAAP** (International Girls' Ambition &
Achievement Program), which helps girls ages 13 to 17 find scholarships, fellowships,
internships, summer programs and contests.

> Status: **Phase 1 (corpus)** and **Phase 2 (indexing and retrieval)** done. Full architecture, eval and latency tables arrive in Phase 6.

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

## Phase 2: index and retrieve

```bash
make index                                  # chunk + embed -> data/index/
make search Q="scholarships for international students under 18"   # all modes side by side
```

- **Chunking:** about 400 bge tokens per chunk with a 60-token overlap. Each chunk starts with
  `Opportunity: <name>`, and its metadata keeps the name, the source URL and the sheet fields.
- **Dense search:** `BAAI/bge-small-en-v1.5` embeddings, L2-normalised, in a FAISS `IndexFlatIP`
  (inner product = cosine). Queries get bge's retrieval instruction prefix. Saved files:
  `chunks.jsonl`, `dense.faiss` and `meta.json`, which records the models, chunk settings and a hash of the corpus.
- **Keyword search (BM25):** rebuilt from `chunks.jsonl` each time the index loads, so it can never
  drift from the dense index. It uses Lucene's IDF formula, because rank_bm25's Okapi formula
  zeroes out words that appear in exactly half the chunks.
- **Hybrid:** reciprocal rank fusion (k=60) of the top 50 results from each of dense and BM25.
- **Hybrid + rerank:** `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores the top 30 fused results.

Pick a mode with `SCHOLARRAG_RETRIEVAL_MODE` = `dense` | `bm25` | `hybrid` | `hybrid_rerank`
(default), or `--mode`. `SCHOLARRAG_RERANK_DEPTH` sets how many fused results the reranker sees.
In code, `Retriever.with_config(...)` sweeps settings without reloading the models, and
`search(..., filter_fn=...)` filters on metadata in every mode.

Run the real-model test with `SCHOLARRAG_TEST_MODELS=1 make test`.

## Tests

```bash
make test
```

The tests never touch the network: HTTP goes through `httpx.MockTransport`, and the rate limiter uses a fake clock.
