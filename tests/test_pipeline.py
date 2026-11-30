import csv
import dataclasses
import json
from datetime import date

from scholarrag.chunking import chunk_documents
from scholarrag.config import IngestConfig
from scholarrag.documents import read_jsonl
from scholarrag.ingest.fetcher import DomainRateLimiter, PoliteFetcher
from scholarrag.ingest.pipeline import run_ingest
from scholarrag.stats import corpus_stats
from scholarrag.tokenization import RegexTokenizer


def make_cfg(tmp_path, csv_path):
    return dataclasses.replace(
        IngestConfig(),
        csv_path=csv_path,
        raw_dir=tmp_path / "raw",
        corpus_path=tmp_path / "corpus" / "documents.jsonl",
        stats_path=tmp_path / "corpus" / "stats.json",
        dead_links_path=tmp_path / "dead_links.csv",
        robots_blocked_path=tmp_path / "robots_blocked.csv",
        max_workers=2,
        min_text_chars=50,
    )


def run(fake_site, tmp_path, sample_csv):
    cfg = make_cfg(tmp_path, sample_csv)
    fetcher = PoliteFetcher(cfg.raw_dir, "test-agent", client=fake_site.client(),
                            limiter=DomainRateLimiter(0))
    return cfg, run_ingest(cfg, fetcher=fetcher, today=date(2026, 11, 30))


def test_end_to_end(fake_site, tmp_path, sample_csv):
    cfg, report = run(fake_site, tmp_path, sample_csv)

    docs = list(read_jsonl(cfg.corpus_path))
    assert len(docs) == len(report.documents)
    cards = [d for d in docs if d.metadata["doc_kind"] == "card"]
    pages = [d for d in docs if d.metadata["doc_kind"] == "page"]

    # Discontinued row skipped; 4 active rows -> 4 cards
    assert {d.opportunity for d in cards} == {
        "Stellar Summer Science", "Gone Program", "Blocked Fellowship", "No Link Scholarship"}
    assert report.n_discontinued == 1

    # Stellar: home + eligibility + faq + apply (redirected); robots-blocked /private skipped
    stellar = [d for d in pages if d.opportunity == "Stellar Summer Science"]
    urls = {d.metadata["source_url"] for d in stellar}
    assert urls == {
        "https://stellar.example.org/",
        "https://stellar.example.org/eligibility",
        "https://stellar.example.org/faq",
        "https://stellar.example.org/apply-now",
    }
    assert "https://stellar.example.org/private/deadlines" not in fake_site.urls()
    for d in stellar:
        m = d.metadata
        assert m["opportunity"] == "Stellar Summer Science"
        assert m["type"] == "Summer program" and m["field"] == "STEM"
        assert len(m["fetch_date"]) == 10
        assert m["under_sheet_path"] is True  # sheet link is the site root

    # Dead-link log: 404 + empty link; blocked site is NOT a dead link
    with cfg.dead_links_path.open() as f:
        dead = list(csv.DictReader(f))
    assert {r["opportunity"]: r["reason"] for r in dead} == {
        "Gone Program": "http_404",
        "No Link Scholarship": "missing_or_invalid_url",
    }
    assert dead[0]["sheet_row"] in {"4", "6"}

    with cfg.robots_blocked_path.open() as f:
        blocked = {r["url"] for r in csv.DictReader(f)}
    assert "https://blocked.example.org/" in blocked
    assert "https://stellar.example.org/private/deadlines" in blocked


def test_rerun_uses_cache_only(fake_site, tmp_path, sample_csv):
    run(fake_site, tmp_path, sample_csv)
    page_requests = [u for u in fake_site.urls() if "stellar" in u and not u.endswith("robots.txt")]
    fake_site.requests.clear()
    _, report = run(fake_site, tmp_path, sample_csv)
    refetched = [u for u in fake_site.urls() if "stellar" in u and not u.endswith("robots.txt")]
    assert page_requests and refetched == []  # cached pages never re-fetched
    # robots.txt is only re-read because one URL was blocked (and so never cached)
    assert fake_site.urls().count("https://stellar.example.org/robots.txt") <= 1
    assert report.fetch_stats["cache_hits"] >= 4


def test_output_is_deterministic(fake_site, tmp_path, sample_csv):
    cfg, _ = run(fake_site, tmp_path, sample_csv)
    first = cfg.corpus_path.read_text()
    run(fake_site, tmp_path, sample_csv)
    assert cfg.corpus_path.read_text() == first


def test_stats(fake_site, tmp_path, sample_csv):
    _, report = run(fake_site, tmp_path, sample_csv)
    tok = RegexTokenizer()
    chunks = chunk_documents(report.documents, tok)
    s = corpus_stats(report.documents, chunks, tok)
    assert s["documents"] == len(report.documents)
    assert s["documents_by_kind"]["card"] == 4
    assert s["chunks"] >= s["documents"]
    assert s["document_tokens_total"] > 0
    assert "Gone Program" in s["opportunities_without_web_pages"]
    json.dumps(s)  # serialisable
