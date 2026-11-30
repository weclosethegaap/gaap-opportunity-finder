"""Shared fixtures: a fake web served through httpx.MockTransport (no network in tests)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import httpx
import pytest

LOREM = (
    "Students between the ages of 14 and 17 may apply. Applicants must be enrolled in "
    "secondary school and demonstrate interest in science. The program is free and "
    "includes housing, meals and a travel stipend for every participant. "
)


def page(title: str, body: str, links: list[tuple[str, str]] = ()) -> str:
    anchors = "\n".join(f'<li><a href="{h}">{t}</a></li>' for h, t in links)
    return textwrap.dedent(f"""\
        <html><head><title>{title}</title></head><body>
        <nav><ul>{anchors}</ul></nav>
        <main><article><h1>{title}</h1>
        {"".join(f"<p>{body}</p>" for _ in range(4))}
        </article></main>
        <footer>Copyright</footer></body></html>""")


class FakeWeb:
    """Routes: {url: (status, headers, body)}. Records every request."""

    def __init__(self, routes: dict[str, tuple[int, dict, str]]):
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url not in self.routes:
            if url.endswith("/robots.txt"):
                return httpx.Response(404)
            return httpx.Response(404, text="not found")
        status, headers, body = self.routes[url]
        headers = {"content-type": "text/html; charset=utf-8"} | headers
        return httpx.Response(status, headers=headers, text=body)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]


@pytest.fixture
def fake_site() -> FakeWeb:
    home = page(
        "Stellar Summer Science",
        LOREM,
        links=[
            ("/eligibility", "Eligibility"),
            ("/faq", "FAQ"),
            ("/apply#form", "How to apply"),
            ("/donate", "Donate to eligibility fund"),
            ("/about", "About us"),
            ("https://other.org/faq", "Partner FAQ"),
            ("/files/rules.pdf", "Official rules (PDF)"),
            ("/private/deadlines", "Deadlines"),
        ],
    )
    return FakeWeb({
        "https://stellar.example.org/robots.txt": (200, {"content-type": "text/plain"},
                                                   "User-agent: *\nDisallow: /private/\n"),
        "https://stellar.example.org/": (200, {}, home),
        "https://stellar.example.org/eligibility": (200, {}, page("Eligibility", LOREM)),
        "https://stellar.example.org/faq": (200, {}, page("FAQ", "Is it free? Yes. " + LOREM)),
        "https://stellar.example.org/apply": (301, {"location": "/apply-now"}, ""),
        "https://stellar.example.org/apply-now": (200, {}, page("Apply now", "Submit an essay. " + LOREM)),
        "https://dead.example.org/robots.txt": (404, {}, ""),
        "https://dead.example.org/program": (404, {}, "gone"),
        "https://blocked.example.org/robots.txt": (200, {"content-type": "text/plain"},
                                                   "User-agent: ScholarRAG\nDisallow: /\n"),
    })


SAMPLE_CSV = """\
Opportunity,Type,Field,Who can apply,Where,Cost,What you get,Usual deadline,Link,Status,Notes
Stellar Summer Science,Summer program,STEM,Ages 14-17,USA (residential),Free,Housing and stipend,March,https://stellar.example.org/,Open,Verified 2026
Old Prize,Contest,Writing,Ages 13-18,Online,Free,Cash prize,May,https://old.example.org/,Discontinued,
Gone Program,Internship,Medicine,Ages 16-17,UK,Free,Placement,January,https://dead.example.org/program,Open,
Blocked Fellowship,Fellowship,Policy,Ages 15-17,Worldwide,Free,Mentoring,Rolling,https://blocked.example.org/,Open,
No Link Scholarship,Scholarship,Any,Ages 13-17,Worldwide,Free,$500,June,,Open,
"""


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    p = tmp_path / "opportunities.csv"
    p.write_text(SAMPLE_CSV, encoding="utf-8")
    return p
