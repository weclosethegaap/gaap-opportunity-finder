"""HTML -> clean text. trafilatura first, readability-lxml as a fallback."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import lxml.html
import trafilatura

log = logging.getLogger(__name__)


@dataclass
class CleanResult:
    text: str
    title: str
    method: str  # "trafilatura" | "readability" | "none"


def normalize_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _trafilatura(html: str, url: str | None) -> tuple[str, str]:
    text = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        include_links=False,
        favor_recall=True,
        # trafilatura's dedup uses a process-wide cache, which makes output depend on
        # processing order across documents and threads. We dedupe whole pages ourselves.
        deduplicate=False,
    ) or ""
    title = ""
    try:
        meta = trafilatura.extract_metadata(html, default_url=url)
        title = (meta.title or "") if meta else ""
    except Exception:  # metadata is best effort
        pass
    return text, title


def _readability(html: str) -> tuple[str, str]:
    from readability import Document as ReadabilityDoc

    rd = ReadabilityDoc(html)
    summary = rd.summary(html_partial=True)
    text = lxml.html.fromstring(summary).text_content() if summary.strip() else ""
    return text, rd.short_title() or ""


def html_to_text(html: str, url: str | None = None, min_chars: int = 200) -> CleanResult:
    text, title, method = "", "", "none"
    try:
        text, title = _trafilatura(html, url)
        method = "trafilatura"
    except Exception as e:
        log.debug("trafilatura failed on %s: %s", url, e)
    text = normalize_whitespace(text)

    if len(text) < min_chars:
        try:
            r_text, r_title = _readability(html)
            r_text = normalize_whitespace(r_text)
            if len(r_text) > len(text):
                text, method = r_text, "readability"
                title = title or r_title
        except Exception as e:
            log.debug("readability failed on %s: %s", url, e)

    if not text:
        method = "none"
    return CleanResult(text=text, title=" ".join(title.split()), method=method)
