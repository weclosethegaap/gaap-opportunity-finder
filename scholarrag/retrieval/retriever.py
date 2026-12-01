"""Configurable retrieval: dense only, BM25 only, hybrid (RRF), hybrid + cross-encoder rerank."""

from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from scholarrag.chunking import Chunk
from scholarrag.config import RETRIEVAL_MODES, RetrievalConfig
from scholarrag.retrieval.cache import CachedEmbedder, CachedReranker
from scholarrag.retrieval.fusion import reciprocal_rank_fusion
from scholarrag.retrieval.index import IndexStore
from scholarrag.retrieval.models import CrossEncoderReranker, Embedder, Reranker, STEmbedder

log = logging.getLogger(__name__)

MetadataFilter = Callable[[dict], bool]


@dataclass
class SearchResult:
    chunk: Chunk
    score: float                 # the final stage's score (cosine, BM25, RRF or cross-encoder)
    ranks: dict[str, int] = field(default_factory=dict)  # 1-based rank per stage, for debugging

    @property
    def opportunity(self) -> str:
        return self.chunk.metadata["opportunity"]

    @property
    def source_url(self) -> str:
        return self.chunk.metadata.get("source_url", "")


def unique_opportunities(results: list[SearchResult]) -> list[str]:
    """Opportunity names in first-seen order (the unit the eval scores at)."""
    seen: dict[str, None] = {}
    for r in results:
        seen.setdefault(r.opportunity, None)
    return list(seen)


class Retriever:
    def __init__(self, store: IndexStore, cfg: RetrievalConfig,
                 embedder: Embedder | None = None, reranker: Reranker | None = None):
        self.store = store
        self.cfg = cfg
        self.embedder = embedder
        self.reranker = reranker
        built_with = store.meta.get("embed_model")
        if embedder is not None and built_with and built_with != embedder.name:
            raise ValueError(f"Index was built with {built_with!r} but query embedder is {embedder.name!r}")

    @classmethod
    def from_config(cls, cfg: RetrievalConfig, modes: tuple[str, ...] | None = None) -> "Retriever":
        """Load the index plus only the models the given modes need (default: cfg.mode)."""
        modes = modes or (cfg.mode,)
        store = IndexStore.load(cfg.index_dir)
        needs_dense = any(m != "bm25" for m in modes)
        needs_rerank = "hybrid_rerank" in modes
        embedder = STEmbedder(cfg.embed_model, cfg.query_instruction, device=cfg.device) if needs_dense else None
        reranker = CrossEncoderReranker(cfg.rerank_model, device=cfg.device) if needs_rerank else None
        if embedder is not None and cfg.query_cache_size > 0:
            embedder = CachedEmbedder(embedder, cfg.query_cache_size, cfg.query_disk_cache)
        if reranker is not None and cfg.rerank_cache_size > 0:
            reranker = CachedReranker(reranker, cfg.rerank_cache_size)
        return cls(store, cfg, embedder, reranker)

    # ---- stages -----------------------------------------------------------------------

    def _allowed_mask(self, filter_fn: MetadataFilter | None) -> np.ndarray | None:
        if filter_fn is None:
            return None
        return np.fromiter((bool(filter_fn(c.metadata)) for c in self.store.chunks),
                           dtype=bool, count=len(self.store))

    def dense_search(self, query: str, depth: int, allowed: np.ndarray | None = None,
                     timings: dict | None = None) -> list[tuple[int, float]]:
        if self.embedder is None:
            raise RuntimeError("Dense retrieval needs an embedder")
        n = len(self.store)
        if n == 0:
            return []
        t0 = time.perf_counter()
        q = self.embedder.encode_query(query).reshape(1, -1).astype(np.float32)
        t1 = time.perf_counter()
        # Flat index: with a filter, score everything and filter afterwards (exact, cheap at this size).
        fetch = n if allowed is not None else min(depth, n)
        scores, ids = self.store.search_dense(q, fetch)
        if timings is not None:
            timings["embed_ms"] = (t1 - t0) * 1000
            timings["faiss_ms"] = (time.perf_counter() - t1) * 1000
        out = []
        for i, s in zip(ids[0], scores[0]):
            if i < 0 or (allowed is not None and not allowed[i]):
                continue
            out.append((int(i), float(s)))
            if len(out) == depth:
                break
        return out

    def bm25_search(self, query: str, depth: int, allowed: np.ndarray | None = None,
                    timings: dict | None = None) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        hits = self.store.bm25.search(query, depth, allowed)
        if timings is not None:
            timings["bm25_ms"] = (time.perf_counter() - t0) * 1000
        return hits

    # ---- pipeline ---------------------------------------------------------------------

    def search(self, query: str, k: int | None = None, mode: str | None = None,
               filter_fn: MetadataFilter | None = None,
               rerank_depth: int | None = None, timings: dict | None = None) -> list[SearchResult]:
        """Search. Pass a dict as `timings` to get per-stage milliseconds
        (embed_ms, faiss_ms, bm25_ms, rerank_ms) for benchmarking."""
        cfg = self.cfg
        k = k or cfg.k
        mode = mode or cfg.mode
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown mode {mode!r}; choose from {RETRIEVAL_MODES}")
        if not query.strip():
            return []
        allowed = self._allowed_mask(filter_fn)
        chunks = self.store.chunks

        if mode == "dense":
            hits = self.dense_search(query, k, allowed, timings)
            return [SearchResult(chunks[i], s, {"dense": r}) for r, (i, s) in enumerate(hits, 1)]
        if mode == "bm25":
            hits = self.bm25_search(query, k, allowed, timings)
            return [SearchResult(chunks[i], s, {"bm25": r}) for r, (i, s) in enumerate(hits, 1)]

        dense_hits = self.dense_search(query, cfg.candidate_depth, allowed, timings)
        bm25_hits = self.bm25_search(query, cfg.candidate_depth, allowed, timings)
        dense_rank = {i: r for r, (i, _) in enumerate(dense_hits, 1)}
        bm25_rank = {i: r for r, (i, _) in enumerate(bm25_hits, 1)}
        fused = reciprocal_rank_fusion([[i for i, _ in dense_hits], [i for i, _ in bm25_hits]], cfg.rrf_k)

        def ranks_for(i: int, fused_rank: int) -> dict[str, int]:
            r = {"fused": fused_rank}
            if i in dense_rank:
                r["dense"] = dense_rank[i]
            if i in bm25_rank:
                r["bm25"] = bm25_rank[i]
            return r

        if mode == "hybrid":
            return [SearchResult(chunks[i], s, ranks_for(i, r))
                    for r, (i, s) in enumerate(fused[:k], 1)]

        # hybrid_rerank
        if self.reranker is None:
            raise RuntimeError("hybrid_rerank needs a reranker")
        depth = rerank_depth or cfg.rerank_depth
        pool = fused[:depth]
        t0 = time.perf_counter()
        scores = self.reranker.score(query, [chunks[i].text for i, _ in pool])
        if timings is not None:
            timings["rerank_ms"] = (time.perf_counter() - t0) * 1000
        order = sorted(range(len(pool)), key=lambda j: (-scores[j], j))  # stable on fused order
        results = []
        for new_rank, j in enumerate(order[:k], 1):
            i = pool[j][0]
            r = ranks_for(i, j + 1)
            r["rerank"] = new_rank
            results.append(SearchResult(chunks[i], float(scores[j]), r))
        return results

    def with_config(self, **changes) -> "Retriever":
        """Same index and models, different settings (used by the eval to sweep configs)."""
        return Retriever(self.store, dataclasses.replace(self.cfg, **changes), self.embedder, self.reranker)
