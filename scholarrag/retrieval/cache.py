"""Caches for repeated work at query time.

- Query-embedding cache: in-memory LRU, plus an optional on-disk cache that survives restarts.
- Rerank-score cache: in-memory LRU of cross-encoder scores for (query, passage) pairs, so a
  repeated question only scores passages it hasn't seen with that question.

Privacy: keys are SHA-256 hashes, so question text is never stored as a key, in memory or on
disk. The on-disk cache is OFF by default. Even hashed, a stored embedding is derived from what a
student typed, and embeddings can partly be inverted. Turn it on only if that's acceptable, and
clear it like any other user data.

Keys include the model name, so changing models can never serve stale vectors or scores. Queries
are normalized only by collapsing whitespace: both models lowercase internally, but we don't rely on it.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np

from scholarrag.retrieval.models import Embedder, Reranker


def _norm(text: str) -> str:
    return " ".join(text.split())


def _h(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class LRUCache:
    """Thread-safe LRU with hit/miss counters."""

    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                self.hits += 1
                return self._d[key]
            self.misses += 1
            return None

    def put(self, key, value) -> None:
        if self.maxsize <= 0:
            return
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self.hits = self.misses = 0

    def __len__(self) -> int:
        return len(self._d)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"size": len(self), "maxsize": self.maxsize, "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else None}


class CachedEmbedder:
    """Wraps an Embedder; caches query vectors. Passage encoding (index build) passes through."""

    def __init__(self, inner: Embedder, maxsize: int = 2048, disk_dir: Path | None = None):
        self.inner = inner
        self.name, self.dim = inner.name, inner.dim
        self._mem = LRUCache(maxsize)
        self._disk = disk_dir
        self.disk_hits = 0
        if disk_dir is not None:
            disk_dir.mkdir(parents=True, exist_ok=True)

    def encode_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return self.inner.encode_passages(texts, show_progress=show_progress)

    def _disk_path(self, key: str) -> Path:
        return self._disk / key[:2] / f"{key}.npy"

    def encode_query(self, text: str) -> np.ndarray:
        key = _h(self.name, getattr(self.inner, "query_instruction", ""), _norm(text))
        vec = self._mem.get(key)
        if vec is not None:
            return vec
        if self._disk is not None:
            p = self._disk_path(key)
            if p.exists():
                try:
                    vec = np.load(p, allow_pickle=False)
                    if vec.shape == (self.dim,):
                        self.disk_hits += 1
                        self._mem.put(key, vec)
                        return vec
                except (OSError, ValueError):
                    pass  # corrupt file: recompute and overwrite
        vec = np.ascontiguousarray(self.inner.encode_query(text), dtype=np.float32)
        vec.setflags(write=False)  # shared between callers: make accidental mutation an error
        self._mem.put(key, vec)
        if self._disk is not None:
            p = self._disk_path(key)
            p.parent.mkdir(exist_ok=True)
            tmp = p.with_suffix(".tmp.npy")
            np.save(tmp, vec, allow_pickle=False)
            tmp.replace(p)
        return vec

    def clear(self) -> None:
        self._mem.clear()
        self.disk_hits = 0

    def stats(self) -> dict:
        return self._mem.stats() | {"disk_hits": self.disk_hits, "disk": self._disk is not None}


class CachedReranker:
    """Wraps a Reranker; scores only the (query, passage) pairs not already cached."""

    def __init__(self, inner: Reranker, maxsize: int = 100_000):
        self.inner = inner
        self.name = inner.name
        self._mem = LRUCache(maxsize)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        q = _norm(query)
        keys = [_h(self.name, q, p) for p in passages]
        scores = np.empty(len(passages), dtype=np.float32)
        todo: list[int] = []
        for j, k in enumerate(keys):
            s = self._mem.get(k)
            if s is None:
                todo.append(j)
            else:
                scores[j] = s
        if todo:
            fresh = self.inner.score(query, [passages[j] for j in todo])
            for j, s in zip(todo, fresh):
                scores[j] = float(s)
                self._mem.put(keys[j], float(s))
        return scores

    def clear(self) -> None:
        self._mem.clear()

    def stats(self) -> dict:
        return self._mem.stats()
