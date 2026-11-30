"""BM25 over chunk text, with a small, dependency-free analyzer."""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = frozenset("""
a an and are as at be but by can could do does for from had has have how i if in into is it
its me my of on or our so that the their them then there these they this to was we were what
when where which who whom why will with would you your about any some just also than too very
""".split())

_TOKEN = re.compile(r"[a-z0-9]+")


def _light_stem(tok: str) -> str:
    """Fold common English plurals so "scholarships" matches "scholarship"."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def analyze(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, fold plurals. Numbers are kept
    (ages and grades like "15" or "11th" matter here)."""
    return [_light_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class LuceneIdfBM25(BM25Okapi):
    """BM25Okapi scoring with Lucene's IDF, log(1 + (N - n + 0.5) / (n + 0.5)).

    rank_bm25's Okapi IDF is exactly 0 for a term in half the documents (so those matches
    vanish) and negative above half (patched to a small constant). Lucene's form is
    always positive and monotone in rarity.
    """

    def _calc_idf(self, nd):
        n_docs = self.corpus_size
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / max(len(self.idf), 1)


class BM25Index:
    def __init__(self, texts: Sequence[str]):
        self._n = len(texts)
        # BM25 can't take an empty corpus or all-empty docs; guard so search just returns [].
        tokenized = [analyze(t) or ["\x00"] for t in texts]
        self._bm25 = LuceneIdfBM25(tokenized) if self._n else None

    def __len__(self) -> int:
        return self._n

    def search(self, query: str, depth: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top `depth` (row, score) pairs with score > 0. Rows with no query-term overlap
        are dropped: their BM25 "rank" carries no signal and would only add noise to fusion."""
        terms = analyze(query)
        if not terms or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(terms)
        if allowed is not None:
            scores = np.where(allowed, scores, 0.0)
        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        # stable sort: equal scores keep corpus order -> deterministic
        top = positive[np.argsort(-scores[positive], kind="stable")][:depth]
        return [(int(i), float(scores[i])) for i in top]
