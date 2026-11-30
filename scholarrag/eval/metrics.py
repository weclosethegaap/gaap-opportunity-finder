"""Retrieval and answer metrics. Pure functions over plain data, so every number in a report
can be recomputed from the saved per-question JSON."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np

from scholarrag.ingest.links import canonical


def _norm(name: str) -> str:
    return " ".join(name.casefold().split())


def distinct(names: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for n in names:
        seen.setdefault(n, None)
    return list(seen)


def recall_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float | None:
    """|gold ∩ ranked[:k]| / |gold| over opportunity names. None when there is no gold
    (unanswerable questions don't count toward recall)."""
    g = {_norm(x) for x in gold}
    if not g:
        return None
    top = {_norm(x) for x in ranked[:k]}
    return len(g & top) / len(g)


def reciprocal_rank(ranked: Sequence[str], gold: Sequence[str]) -> float | None:
    g = {_norm(x) for x in gold}
    if not g:
        return None
    for i, name in enumerate(ranked, 1):
        if _norm(name) in g:
            return 1.0 / i
    return 0.0


def retrieval_metrics(chunk_opportunities: Sequence[str], gold: Sequence[str], k: int = 5) -> dict:
    """chunk_opportunities: opportunity name of each retrieved chunk, best first (deep list).

    recall@k          - over the first k *chunks*: what the generator actually sees
    recall@k_distinct - over the first k *distinct opportunities* in the deep list
    mrr               - reciprocal rank of the first gold opportunity among distinct opportunities
    """
    opps = distinct(chunk_opportunities)
    return {
        f"recall@{k}": recall_at_k(distinct(chunk_opportunities[:k]), gold, k),
        f"recall@{k}_distinct": recall_at_k(opps, gold, k),
        "mrr": reciprocal_rank(opps, gold),
        f"distinct_in_top{k}": len(distinct(chunk_opportunities[:k])),
    }


# ---- answers --------------------------------------------------------------------------

_MD_LINK = re.compile(r"\[[^\]]*\]\((https?://[^)\s]+)\)")
_BARE = re.compile(r"\bhttps?://[^\s<>()\[\]]+")  # markdown links are removed before this runs


def extract_urls(text: str) -> list[str]:
    urls = _MD_LINK.findall(text)
    stripped = _MD_LINK.sub(" ", text)
    urls += [u.rstrip(".,;:!?'\"") for u in _BARE.findall(stripped)]
    return distinct(urls)


def citation_url_validity(answer: str, allowed_urls: Iterable[str]) -> dict:
    """Deterministic check: every URL in the answer must come from the retrieved sources."""
    allowed = {canonical(u) for u in allowed_urls if u}
    urls = extract_urls(answer)
    invalid = [u for u in urls if canonical(u) not in allowed]
    return {
        "urls": urls,
        "invalid_urls": invalid,
        "url_validity": (len(urls) - len(invalid)) / len(urls) if urls else None,
    }


def faithfulness_from_judgement(j: dict) -> dict:
    """Strict: only fully supported claims count. Answers with no factual claims (e.g. a
    clean "I don't have that") score 1.0 and are flagged."""
    claims = j.get("claims", [])
    n = len(claims)
    supported = sum(c.get("verdict") == "supported" for c in claims)
    partial = sum(c.get("verdict") == "partial" for c in claims)
    cited = [c for c in claims if c.get("cited_url")]
    correct = sum(bool(c.get("citation_correct")) for c in cited)
    return {
        "n_claims": n,
        "n_supported": supported,
        "n_partial": partial,
        "n_unsupported": n - supported - partial,
        "faithfulness": supported / n if n else 1.0,
        "no_claims": n == 0,
        "n_cited_claims": len(cited),
        "citation_accuracy": correct / len(cited) if cited else None,
        "abstained": bool(j.get("abstained", False)),
    }


# ---- aggregation ----------------------------------------------------------------------

def mean_ci(values: Sequence[float | None], n_boot: int = 2000, seed: int = 0,
            alpha: float = 0.05) -> dict:
    """Mean with a percentile-bootstrap confidence interval; None values are skipped."""
    xs = np.array([v for v in values if v is not None], dtype=float)
    if xs.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    boots = rng.choice(xs, size=(n_boot, xs.size), replace=True).mean(axis=1)
    return {"mean": float(xs.mean()), "lo": float(np.quantile(boots, alpha / 2)),
            "hi": float(np.quantile(boots, 1 - alpha / 2)), "n": int(xs.size)}
