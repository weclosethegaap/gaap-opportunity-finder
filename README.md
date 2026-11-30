# ScholarRAG

Retrieval-augmented advising assistant for **GAAP** (International Girls' Ambition &
Achievement Program), which helps girls ages 13 to 17 find scholarships, fellowships,
internships, summer programs and contests.

> Status: Phases 1–3 (corpus, retrieval, evaluation harness) done. No final metrics yet: the
> question labels haven't been reviewed. Full architecture, eval and latency tables arrive in Phase 6.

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

## Phase 3: evaluation

Claude settings come from the environment only: `ANTHROPIC_API_KEY`, `CLAUDE_MODEL`, and optionally
`CLAUDE_JUDGE_MODEL`, `CLAUDE_EFFORT` / `CLAUDE_JUDGE_EFFORT` and `CLAUDE_FALLBACKS=off`. Every
command that calls Claude says how many calls it will make, and only runs with `--yes`.

1. **Draft questions**: `make draft-questions` writes `eval/questions.jsonl` (default 120 single +
   60 multi + 20 unanswerable, plus your 3 seed questions). Claude sees the whole sheet, so gold
   labels for broad questions come from the sheet and not from what retrieval happens to find.
   Gold names that don't exactly match the sheet are dropped and noted in `notes`. Every item has
   `needs_review: true`. The script won't overwrite an existing file without `--force`.
2. **Review**: fix `gold_opportunities` and `reference_answer`, delete weak items, and set
   `needs_review: false` on the ones you keep.
3. **Run**: `make eval` (retrieval only, free) or `make eval-full` (adds answers, the judge and
   citation checks). `EVAL_ARGS="--modes hybrid,hybrid_rerank --limit 20"` narrows a run.

Metrics, per retrieval config, with 95% bootstrap intervals:

| Metric | Definition |
|---|---|
| Recall@5 | share of gold opportunities among the 5 chunks the model actually sees |
| Recall@5 (distinct) | the same, over the first 5 *different* opportunities in the top 50 chunks |
| MRR | reciprocal rank of the first gold opportunity among distinct opportunities |
| Faithfulness | strict: fully supported claims / all claims, judged by Claude against the retrieved chunks; each claim's verdict and reason is saved |
| Citation accuracy | of the claims tied to a link, the share the linked source actually supports (judge) |
| Valid links | share of URLs in the answer that appear in the retrieved sources (checked by code) |
| Abstains when uncovered | on unanswerable questions, how often the answer says the list doesn't cover it |

Each run writes `eval/reports/<run_id>/` with `run.json` (git commit, file hashes, index metadata,
models, prompt and rubric versions) and `results_<mode>.json` (retrieved chunks, answer, judge
claims and per-question metrics), plus `eval/reports/<run_id>.md`. To rebuild a report from the
raw data, run `python -m scholarrag.eval.report eval/reports/<run_id>`. Claude responses are cached in
`eval/cache/`, so reruns are free and interrupted runs pick up where they stopped.

**Reports are stamped DRAFT while any label still has `needs_review: true`, and `--final` refuses to run until every label has been reviewed.**

## Tests

```bash
make test
```

The tests never touch the network: HTTP goes through `httpx.MockTransport`, and the rate limiter uses a fake clock.
