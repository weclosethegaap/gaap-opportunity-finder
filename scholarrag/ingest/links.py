"""Pick up to N same-site pages linked from an opportunity's page that look useful
for advising: eligibility, FAQ, how to apply, deadlines."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlparse

import lxml.html

# (pattern, weight). Matched against "path words + anchor text", lowercased,
# with - _ / . turned into spaces.
POSITIVE: list[tuple[str, float]] = [
    (r"\beligib", 3), (r"\brequirement", 3), (r"\bcriteria\b", 3), (r"\bqualif", 3),
    (r"\bwho can apply\b", 3), (r"\bfaqs?\b", 3), (r"\bfrequently asked\b", 3),
    (r"\bdeadlines?\b", 3), (r"\bimportant dates\b", 3), (r"\bkey dates\b", 3),
    (r"\bhow to apply\b", 3), (r"\bapply\b", 2), (r"\bapplication", 2), (r"\bapplying\b", 2),
    (r"\btimeline\b", 2), (r"\bdates\b", 1.5), (r"\badmissions?\b", 2), (r"\bselection\b", 1.5),
    (r"\brules\b", 2), (r"\bguidelines\b", 2), (r"\bfinancial aid\b", 2), (r"\btuition\b", 1.5),
    (r"\bcost\b", 1), (r"\bfees?\b", 1), (r"\bstipend\b", 1.5), (r"\bprizes?\b", 1),
    (r"\bawards?\b", 1), (r"\bscholarships?\b", 1), (r"\binternational\b", 1),
    # Weaker "this is about the program itself" signals, for sites whose nav says
    # "Competition" or "Get involved" rather than "Eligibility".
    (r"\bprograms?\b", 1), (r"\bcompetitions?\b", 1.5), (r"\bchallenge\b", 1),
    (r"\bparticipate\b", 1), (r"\bget involved\b", 1), (r"\bget started\b", 1),
    (r"\bstudents?\b", 1), (r"\bcurriculum\b", 1), (r"\boverview\b", 1),
]
CHILD_PAGE_BONUS = 1.5  # page lives under the sheet link's path, e.g. /programs/x under /programs
NEGATIVE: list[str] = [
    r"\blog ?in\b", r"\bsign ?in\b", r"\bsign ?up\b", r"\bregister\b(?! for)", r"\baccount\b",
    r"\bdonat", r"\bgive\b", r"\bprivacy\b", r"\bterms\b", r"\bcookie", r"\bpress\b",
    r"\bnews\b", r"\bblog\b", r"\bshop\b", r"\bcart\b", r"\bstore\b", r"\bcareers? at\b",
    r"\bstaff\b", r"\bboard\b", r"\bpodcast\b", r"\bevents? calendar\b",
    r"\bmedia ?kit\b", r"\bgallery\b", r"\bcdn cgi\b", r"\bwp (?:content|json|admin)\b",
]
SKIP_EXTENSIONS = (
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".zip", ".jpg", ".jpeg",
    ".png", ".gif", ".svg", ".webp", ".mp3", ".mp4", ".mov", ".ics", ".csv", ".xml", ".json",
)

_POS = [(re.compile(p), w) for p, w in POSITIVE]
_NEG = [re.compile(p) for p in NEGATIVE]


def _host(url: str) -> str:
    h = (urlparse(url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def same_site(a: str, b: str) -> bool:
    """Same host ignoring www., or one is a subdomain of the other (apply.x.org ~ x.org)."""
    ha, hb = _host(a), _host(b)
    if not ha or not hb:
        return False
    return ha == hb or ha.endswith("." + hb) or hb.endswith("." + ha)


def canonical(url: str) -> str:
    url, _ = urldefrag(url)
    p = urlparse(url)
    path = p.path.rstrip("/") or "/"
    return p._replace(netloc=p.netloc.lower(), path=path).geturl()


def _words(s: str) -> str:
    return " " + re.sub(r"[\s\-_/.+%]+", " ", s.lower()).strip() + " "


def is_child_page(url: str, parent_url: str) -> bool:
    """True if `url` sits under `parent_url`'s path. A site-root parent contains everything."""
    parent = urlparse(parent_url).path.rstrip("/")
    child = urlparse(url).path.rstrip("/")
    return child.startswith(parent + "/")


def score_link(url: str, anchor: str, parent_url: str | None = None) -> float:
    p = urlparse(url)
    text = _words(p.path + " " + p.query) + _words(anchor)
    if any(n.search(text) for n in _NEG):
        return 0.0
    score = sum(w for rx, w in _POS if rx.search(text))
    # Bonus only when the parent is a real sub-path; under a site root every page is a "child".
    if parent_url and urlparse(parent_url).path.strip("/") and is_child_page(url, parent_url):
        score += CHILD_PAGE_BONUS
    return score


@dataclass
class Candidate:
    url: str
    anchor: str
    score: float


def extract_links(html: str, base_url: str) -> list[tuple[str, str]]:
    try:
        doc = lxml.html.fromstring(html)
    except (ValueError, lxml.etree.ParserError):
        return []
    base = doc.xpath("string(//base/@href)") or base_url
    out = []
    for a in doc.xpath("//a[@href]"):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#", "data:")):
            continue
        try:
            absolute = urljoin(urljoin(base_url, base), href)
        except ValueError:
            continue
        anchor = " ".join(a.text_content().split()) or a.get("title") or a.get("aria-label") or ""
        out.append((absolute, anchor))
    return out


def pick_relevant_links(html: str, page_url: str, max_links: int = 5,
                        min_score: float = 1.0) -> list[Candidate]:
    root = canonical(page_url)
    best: dict[str, Candidate] = {}
    order: dict[str, int] = {}
    for i, (url, anchor) in enumerate(extract_links(html, page_url)):
        if urlparse(url).scheme not in ("http", "https"):
            continue
        if not same_site(url, page_url):
            continue
        c = canonical(url)
        if c == root or urlparse(c).path.lower().endswith(SKIP_EXTENSIONS):
            continue
        s = score_link(c, anchor, page_url)
        if s < min_score:
            continue
        order.setdefault(c, i)
        if c not in best or s > best[c].score:
            best[c] = Candidate(url=c, anchor=anchor, score=s)
    ranked = sorted(best.values(), key=lambda x: (-x.score, order[x.url]))
    return ranked[:max_links]
