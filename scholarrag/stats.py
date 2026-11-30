"""Corpus statistics: documents, chunks, tokens."""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Sequence

from scholarrag.chunking import Chunk
from scholarrag.documents import Document
from scholarrag.tokenization import Tokenizer


def corpus_stats(docs: Sequence[Document], chunks: Sequence[Chunk], tokenizer: Tokenizer) -> dict:
    kinds = Counter(d.metadata.get("doc_kind") for d in docs)
    doc_tokens = [len(tokenizer.spans(d.text)) for d in docs]
    chunk_tokens = [c.n_tokens for c in chunks]
    opps = {d.opportunity for d in docs}
    pages_per_opp = Counter(d.opportunity for d in docs if d.metadata.get("doc_kind") == "page")
    page_counts = [pages_per_opp.get(o, 0) for o in opps]

    def dist(xs: list[int]) -> dict:
        if not xs:
            return {"min": 0, "median": 0, "max": 0, "mean": 0}
        return {"min": min(xs), "median": statistics.median(xs), "max": max(xs),
                "mean": round(statistics.mean(xs), 1)}

    return {
        "tokenizer": tokenizer.name,
        "opportunities": len(opps),
        "documents": len(docs),
        "documents_by_kind": dict(kinds),
        "opportunities_without_web_pages": sorted(o for o in opps if pages_per_opp.get(o, 0) == 0),
        "pages_per_opportunity": dist(page_counts),
        "chunks": len(chunks),
        "document_tokens_total": sum(doc_tokens),
        "chunk_tokens_total": sum(chunk_tokens),  # includes overlap + name prefix
        "tokens_per_document": dist(doc_tokens),
        "tokens_per_chunk": dist(chunk_tokens),
    }


def format_stats(s: dict, extra: dict | None = None) -> str:
    rows = [
        ("Opportunities (active)", s["opportunities"]),
        ("Documents", s["documents"]),
        ("  cards", s["documents_by_kind"].get("card", 0)),
        ("  web pages", s["documents_by_kind"].get("page", 0)),
        ("Pages per opportunity (min/median/max)",
         "{min}/{median}/{max}".format(**s["pages_per_opportunity"])),
        ("Opportunities with no web pages", len(s["opportunities_without_web_pages"])),
        ("Chunks", s["chunks"]),
        ("Tokens in documents", f'{s["document_tokens_total"]:,}'),
        ("Tokens in chunks (incl. overlap/prefix)", f'{s["chunk_tokens_total"]:,}'),
        ("Tokens per chunk (min/median/max)", "{min}/{median}/{max}".format(**s["tokens_per_chunk"])),
        ("Tokenizer", s["tokenizer"]),
    ]
    for k, v in (extra or {}).items():
        rows.append((k, v))
    w = max(len(k) for k, _ in rows)
    lines = ["| " + "Metric".ljust(w) + " | Value |", "|" + "-" * (w + 2) + "|-------|"]
    lines += [f"| {k.ljust(w)} | {v} |" for k, v in rows]
    return "\n".join(lines)
