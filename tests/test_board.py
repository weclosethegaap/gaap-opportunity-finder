"""The free opportunity board: export from the sheet, weekly link check."""

import json
import subprocess
import sys

import httpx

from scholarrag.board import check_links, export
from scholarrag.ingest.cards import read_opportunities
from scholarrag.ingest.fetcher import DomainRateLimiter, FetchResult, PoliteFetcher
from tests.conftest import FakeWeb, page

CSV = """\
Opportunity,Type,Field,Who can apply,Where,Cost,What you get,Usual deadline,Link,Status,Notes
Stellar Science,Summer program,STEM,Girls ages 14-17,Online,Free,Mentoring,March,https://stellar.example.org/,Open,INTERNAL: contact Ms. Lee before listing
Code Cup,Contest,Computer science,Grades 9-12,Worldwide,No fee,Cash prizes,May,code.example.org,Closed for 2026,
Paid Camp,Summer program,Arts,High school students,"Boston, USA","$4,000, not free",Studio time,April,https://camp.example.org,,
Old Prize,Contest,Writing,Ages 13-18,Online,Free,Prize,May,https://old.example.org,Discontinued,
Code Cup,Contest,Math,Ages 13-17,Online,Free,Medals,June,https://cup2.example.org,,
"""


def board_from(tmp_path, csv=CSV, previous=None):
    p = tmp_path / "s.csv"
    p.write_text(csv)
    return export.build_board(read_opportunities(p).opportunities, previous)


def test_export_records(tmp_path):
    b = board_from(tmp_path)
    recs = {r["id"]: r for r in b["opportunities"]}
    assert b["count"] == 4 and set(recs) == {"stellar-science", "code-cup", "paid-camp", "code-cup-2"}
    s = recs["stellar-science"]
    assert (s["is_free"], s["is_online"], s["min_age"], s["max_age"]) == (True, True, 14, 17)
    assert s["link"] == "https://stellar.example.org/" and s["link_check"] is None
    c = recs["code-cup"]
    assert c["closed"] and c["is_free"] and c["is_worldwide"] and (c["min_grade"], c["max_grade"]) == (9, 12)
    assert c["link"] == "https://code.example.org"  # bare domain normalised
    assert not recs["paid-camp"]["is_free"] and recs["paid-camp"]["min_grade"] == 9
    assert b["types"] == ["Contest", "Summer program"]


def test_notes_never_exported(tmp_path):
    out = tmp_path / "o.json"
    md = tmp_path / "o.md"
    export.write_board(board_from(tmp_path), out, md)
    for f in (out, md):
        text = f.read_text()
        assert "INTERNAL" not in text and "Ms. Lee" not in text and "notes" not in text.lower()


def test_markdown_table(tmp_path):
    md = export.render_table(board_from(tmp_path))
    assert "| Opportunity | Type |" in md
    assert "| ⭐ [Stellar Science](https://stellar.example.org/) | Summer program |" in md
    assert "| ⭐ 🔒 [Code Cup](https://code.example.org) |" in md
    assert "Free ✅" in md and "$4,000, not free |" in md


def test_previous_link_checks_kept(tmp_path):
    prev = {"opportunities": [{"link": "https://stellar.example.org/",
                               "link_check": {"status": "dead", "checked_at": "2026-11-30"}}]}
    b = board_from(tmp_path, previous=prev)
    s = next(r for r in b["opportunities"] if r["id"] == "stellar-science")
    assert s["link_check"]["status"] == "dead"
    assert "⚠️ [Stellar Science]" in export.render_table(b)


def test_export_cli(tmp_path, capsys):
    p = tmp_path / "s.csv"
    p.write_text(CSV)
    out, md = tmp_path / "site" / "data" / "o.json", tmp_path / "O.md"
    assert export.main(["--csv", str(p), "--out", str(out), "--md", str(md), "--sample", "--no-research"]) == 0
    data = json.loads(out.read_text())
    assert data["sample"] is True and data["count"] == 4
    assert "1 discontinued skipped" in capsys.readouterr().out
    assert export.main(["--csv", str(tmp_path / "missing.csv")]) == 2


# ---- link check --------------------------------------------------------------------------

def test_classify():
    assert check_links.classify(FetchResult(url="u", html="<p>", fetched_at="x")) == "ok"
    assert check_links.classify(FetchResult(url="u", status=200, error="non_html:application/pdf")) == "ok"
    assert check_links.classify(FetchResult(url="u", status=404, error="http_404")) == "dead"
    assert check_links.classify(FetchResult(url="u", error="connection_error:ConnectError")) == "dead"
    assert check_links.classify(FetchResult(url="u", error="too_many_redirects")) == "dead"
    assert check_links.classify(FetchResult(url="u", status=403, error="http_403")) == "check"
    assert check_links.classify(FetchResult(url="u", error="timeout")) == "check"
    assert check_links.classify(FetchResult(url="u", error="site_error:robots_http_503")) == "check"
    assert check_links.classify(FetchResult(url="u", blocked_by_robots=True, error="robots_disallowed")) == "blocked"


def test_check_board_fetches_fresh_and_reports(tmp_path):
    web = FakeWeb({
        "https://stellar.example.org/": (200, {}, page("Stellar", "Ages 14-17")),
        "https://code.example.org/robots.txt": (200, {"content-type": "text/plain"}, "User-agent: *\nDisallow: /\n"),
        "https://camp.example.org": (403, {}, "forbidden"),
        "https://cup2.example.org": (404, {}, "gone"),
    })
    b = board_from(tmp_path)
    fetcher = PoliteFetcher(None, "test-agent", client=web.client(), limiter=DomainRateLimiter(0))
    results = check_links.check_board(b, fetcher, workers=2)
    status = {r["id"]: r["link_check"]["status"] for r in b["opportunities"]}
    assert status == {"stellar-science": "ok", "code-cup": "blocked", "paid-camp": "check", "code-cup-2": "dead"}
    assert results["https://cup2.example.org"]["http_status"] == 404

    # no cache: a second check fetches again
    n = len([u for u in web.urls() if "stellar" in u and not u.endswith("robots.txt")])
    check_links.check_board(b, fetcher, workers=2)
    assert len([u for u in web.urls() if "stellar" in u and not u.endswith("robots.txt")]) == n + 1
    assert not list(tmp_path.glob("**/*.html"))

    report = check_links.render_report(b, results)
    assert "1 ok, 1 dead, 1 to check, 1 blocked" in report
    lines = [ln for ln in report.splitlines() if ln.startswith("| ") and "Status" not in ln]
    assert lines[0].startswith("| dead | Code Cup | https://cup2.example.org | HTTP 404")
    assert check_links.render_report({"opportunities": []}, {}).strip().endswith("All links look good.")


def test_link_checker_is_lightweight():
    """The weekly GitHub Action installs only httpx. The checker must not pull in torch,
    faiss, transformers or the API stack."""
    code = ("import sys; import scholarrag.board.check_links\n"
            "heavy = [m for m in ('torch', 'faiss', 'transformers', 'sentence_transformers', 'fastapi', "
            "'anthropic', 'trafilatura') if m in sys.modules]\n"
            "print(heavy)")
    r = subprocess.run([sys.executable, "-c", code], cwd=export.ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"


# ---- researched programs merged with GAAP's sheet ----------------------------------------

RESEARCH = """\
Opportunity,Type,Field,Who can apply,Where,Cost,What you get,Usual deadline,Link,Status,Notes,Source page,Verified
Essay Prize,Contest,Writing,Under 19,Online,Free,Scholarships,Usually May,https://essay.example.org/,,,https://essay.example.org/rules,2026-12-01
stellar science,Summer program,STEM,Ages 14-17,Online,Free,x,,https://other.example.org/,,,https://other.example.org/,2026-12-01
Different Name Same Link,Contest,Math,Ages 13-17,Online,Free,x,,https://code.example.org,,,https://code.example.org,2026-12-01
"""


def test_research_merge_and_dedupe(tmp_path):
    sheet = tmp_path / "s.csv"
    sheet.write_text(CSV)
    res = tmp_path / "r.csv"
    res.write_text(RESEARCH)
    research = export.read_research(res)
    assert [o.name for o, _ in research] == ["Essay Prize", "stellar science", "Different Name Same Link"]
    b = export.build_board(read_opportunities(sheet).opportunities, research=research)
    names = [r["name"] for r in b["opportunities"]]
    # same name (case-insensitive) or same official link as a sheet entry -> dropped, sheet wins
    assert "stellar science" not in names and "Different Name Same Link" not in names
    essay = next(r for r in b["opportunities"] if r["name"] == "Essay Prize")
    assert essay["source"] == "research" and essay["verified"] == "2026-12-01"
    assert essay["source_page"] == "https://essay.example.org/rules" and essay["max_age"] == 18
    assert all(r["source"] == "gaap" for r in b["opportunities"] if r["name"] != "Essay Prize")
    assert (b["count_gaap"], b["count_research"]) == (4, 1)
    md = export.render_table(b)
    assert "| ⭐ [Stellar Science](" in md and "| [Essay Prize](" in md


def test_research_file_optional(tmp_path):
    assert export.read_research(tmp_path / "missing.csv") == []
    sheet = tmp_path / "s.csv"
    sheet.write_text(CSV)
    out = tmp_path / "o.json"
    assert export.main(["--csv", str(sheet), "--out", str(out), "--md", str(tmp_path / "o.md"),
                        "--research", str(tmp_path / "missing.csv")]) == 0
    assert json.loads(out.read_text())["count_research"] == 0


def test_bundled_research_file_is_valid():
    """Every researched row has an official link, a source page and a verified date."""
    rows = export.read_research(export.RESEARCH_CSV)
    assert rows, "data/researched_opportunities.csv should not be empty"
    for opp, prov in rows:
        assert opp.link.startswith("https://"), opp.name
        assert prov["source_page"].startswith("https://"), opp.name
        assert len(prov["verified"]) == 10, opp.name
        assert opp.who_can_apply, opp.name
