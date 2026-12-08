# ScholarRAG

Retrieval-augmented advising assistant for **GAAP** (International Girls' Ambition &
Achievement Program), which helps girls ages 13 to 17 find scholarships, fellowships,
internships, summer programs and contests.

**Live board:** https://weclosethegaap.github.io/gaap-opportunity-finder/

> Status: the **free opportunity board** (below) is live. The AI assistant
> (Phases 1–4) is built but optional: it calls the Claude API, which costs money per question.
> Phase 5 (latency) is paused.

## Built by

**Namyanzi Edwards** ([@namyanzie](https://github.com/namyanzie)), co-founder of GAAP.
Designed and built with Claude Code as an AI pair programmer.

What's in it:

- **A free, privacy-first opportunity board** for girls 13–17. It's a static site on GitHub
  Pages with no server, no tracking and no per-search cost, styled in GAAP's brand colours.
- **Search that reads natural questions in the browser.** "free summer science programs, I'm 14"
  becomes age, grade, type and location filters, plus a niche vocabulary so "doctor" finds pre-med
  and research programs.
- **A retrieval pipeline:** sentence-transformers embeddings in FAISS, BM25, reciprocal rank
  fusion and cross-encoder reranking, with each stage switchable for comparison.
- **An evaluation harness:** recall@5 and MRR at the opportunity level, a strict LLM-as-judge for
  faithfulness and citation accuracy, bootstrap confidence intervals, and reproducible
  per-question JSON.
- **An API built for minors:** FastAPI with server-sent-event streaming, allowlist-only logging
  (no question text, ages or IPs) and a test that proves personal details never reach the logs.
- **Automation:** GitHub Actions deploy the board and run a weekly link check. A scheduled AI
  research run finds new programs and checks every fact against the program's official page
  before opening a pull request for human review.
- **170+ automated tests** (pytest).

## Start here: the free opportunity board ($0 to build and run)

A searchable list of GAAP's opportunities that students can use from any phone or computer.
It runs entirely in the browser: no server, no AI bill, no tracking.

- **Natural questions:** students can type "free summer science programs for a 14 year old" or
  "scholarships for girls in Nigeria". Age, grade, "free", "online", the opportunity type and the
  place are picked out of the question and shown as removable chips. The other words are matched
  against the list, with common synonyms (for example, "doctor" also finds medicine).
- **Filters:** type, field, age, grade, location, free only, online only, and hide closed.
- **On every card:** the official link and a reminder that dates change every year.
- **Privacy:** searches never leave the student's device.
- **Weekly link check (free, on GitHub):** each official link is fetched politely, obeying
  robots.txt. Links that look broken get a ⚠️ on the board and are listed in a GitHub issue,
  so you can fix them in the sheet.
- **Suggestions:** a "Suggest an opportunity" form. It's a GitHub issue form, but any form link works.
- **GitHub-style list:** `OPPORTUNITIES.md` holds the full list as one table, like the internship
  lists on GitHub.

### Publish it (one time, about 20 minutes)

1. **Put this project on GitHub** as a *public* repository under a GAAP account (free). Public
   repositories get GitHub Pages and Actions at no cost.
2. **Load GAAP's list.** In the Google Sheet, choose File > Download > CSV and save the file as
   `data/opportunities.csv`. Then run:
   ```bash
   make board
   ```
   This writes `site/data/opportunities.json` and `OPPORTUNITIES.md`. Commit both. The CSV
   itself stays on your computer: it's git-ignored because its Notes column may be internal, and
   Notes are never exported.
3. **Turn on Pages.** In the repository, go to Settings > Pages > Source and choose "GitHub
   Actions". The board then publishes at `https://<account>.github.io/<repo>/` and republishes
   whenever `site/` changes.
4. **Add it to weclosethegaap.com.** Pick one:
   - *Link:* add an "Opportunities" menu item that points to the board's address.
   - *Your own address:* in your domain's DNS settings (Hostinger), add a CNAME record named
     `opportunities` that points to `<account>.github.io`. Then enter
     `opportunities.weclosethegaap.com` under Settings > Pages > Custom domain.
   - *Embed:* if your site builder has an "Embed code" element, paste
     `<iframe src="https://<board address>/" title="GAAP Opportunity Finder" style="width:100%;height:1800px;border:0" loading="lazy"></iframe>`
5. **Suggestions (optional):** in `site/index.html`, set `suggestUrl` to
   `https://github.com/<account>/<repo>/issues/new?template=suggest-opportunity.yml`, or to one of
   GAAP's Jotform or Google Form links.

The weekly link check runs every Monday automatically, and you can also start it by hand from the
Actions tab. To update the list, re-export the sheet, run `make board` and commit. To try it
locally, run `make board-sample` (or `make board`) and then `make board-preview`, and open
http://localhost:8765.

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

## Phase 4: API

```bash
export ANTHROPIC_API_KEY=...   CLAUDE_MODEL=...
make serve                      # uvicorn on :8000, models loaded once at startup
```

| Endpoint | What it does |
|---|---|
| `POST /ask` | `{"question": "...", "filters": {"type", "where", "age", "grade"}}` (filters optional), streamed as server-sent events |
| `GET /health` | 200 when the index, models and Claude config are ready, otherwise 503 with the reason |
| `GET /opportunities/{name}` | the opportunity's sheet fields, card text and fetched source pages (name is case-insensitive) |

SSE events, in order: `meta` (request id and the numbered sources with their links), then many
`token` events, then `done` (stop reason and `retrieval_ms`, `ttft_ms` and `total_ms` timings). A
`replace` event comes before `done` if Claude declines partway through: show its text instead.
`error` carries a generic message.

```bash
curl -N localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "free summer programs for a 15 year old interested in medicine", "filters": {"age": 15}}'
```

**Filters.** `type` and `where` are case-insensitive matches against the sheet. `where` also keeps
opportunities marked Worldwide or Online. `age` (10–19) and `grade` (5–12) are checked against
age and grade limits read from the "Who can apply" text ("ages 14-17", "grades 9-12", "high school
juniors", "under 18", "16+"). An opportunity is only removed when its text clearly rules the
student out. Blank or unreadable eligibility is kept, and the model still sees the text.

**System prompt** ([scholarrag/generation.py](scholarrag/generation.py)): answer only from the
sources, link each opportunity with a URL from the sources, say clearly when the sources don't cover
something, remind students to confirm dates on the official site, write warmly and simply for 13–17
year olds, and never invent deadlines, amounts or eligibility rules. Source text is escaped and
treated as data, not instructions.

**Privacy (users are minors).**
- **Logged:** one JSON line per request, containing only allowlisted fields: a random request id,
  timings, retrieved chunk ids, the mode, which filter *names* were used, status and stop reason.
- **Never logged:** question or answer text, filter values (age, grade, country), or client IPs.
  The uvicorn access log is off. Third-party loggers that could record request bodies are held at WARNING.
- **Allowlist enforced:** `log_event` drops any field not on the allowlist.
- **Requests:** unknown fields such as `name` or `email` are rejected with 422.
- **Errors:** error responses never echo the question.
- **Tested:** a test sends a question containing a name, email, age and address and checks that
  none of it appears in any log line.
- Questions are sent to the Anthropic API to generate answers.

`SCHOLARRAG_CORS_ORIGINS` (comma-separated) turns on CORS for a web front end.

## Tests

```bash
make test
```

The tests never touch the network: HTTP goes through `httpx.MockTransport`, and the rate limiter uses a fake clock.
