"""Reciprocal rank fusion (Cormack, Clarke & Buettcher, 2009)."""

from __future__ import annotations

from typing import Hashable, Sequence, TypeVar

T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(rankings: Sequence[Sequence[T]], k: int = 60) -> list[tuple[T, float]]:
    """Fuse ranked lists: score(d) = sum over lists of 1 / (k + rank), rank starting at 1.

    An item missing from a list contributes nothing for that list. Ties are broken by the
    item's best rank in any list, then by first appearance, so the output is deterministic.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    scores: dict[T, float] = {}
    best_rank: dict[T, int] = {}
    first_seen: dict[T, int] = {}
    seen = 0
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            if item not in first_seen:
                first_seen[item] = seen
                seen += 1
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], first_seen[kv[0]]))
