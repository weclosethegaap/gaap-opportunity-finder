"""Central configuration. Every value can be overridden with an environment variable.

Secrets (ANTHROPIC_API_KEY) and the model name (CLAUDE_MODEL) are read from the
environment only, and only by the modules that need them. Nothing is hardcoded here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("SCHOLARRAG_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def _default_user_agent() -> str:
    ua = os.environ.get("SCHOLARRAG_USER_AGENT")
    if ua:
        return ua
    base = (
        "ScholarRAG/0.1 (nonprofit scholarship-advising research crawler for GAAP; "
        "1 req/s per site; respects robots.txt"
    )
    contact = os.environ.get("SCHOLARRAG_CONTACT")  # e.g. a URL or role mailbox for site owners
    return f"{base}; +{contact})" if contact else f"{base})"


# The product token robots.txt rules are matched against.
ROBOTS_AGENT_TOKEN = "ScholarRAG"


@dataclass(frozen=True)
class IngestConfig:
    csv_path: Path = DATA / "opportunities.csv"
    raw_dir: Path = DATA / "raw"
    corpus_path: Path = DATA / "corpus" / "documents.jsonl"
    stats_path: Path = DATA / "corpus" / "stats.json"
    dead_links_path: Path = DATA / "dead_links.csv"
    robots_blocked_path: Path = DATA / "robots_blocked.csv"
    user_agent: str = field(default_factory=_default_user_agent)
    min_delay_s: float = float(os.environ.get("SCHOLARRAG_MIN_DELAY_S", "1.0"))
    timeout_s: float = float(os.environ.get("SCHOLARRAG_TIMEOUT_S", "20"))
    max_subpages: int = 5
    max_workers: int = int(os.environ.get("SCHOLARRAG_WORKERS", "8"))
    max_redirects: int = 5
    max_bytes: int = 5_000_000
    min_text_chars: int = 200
    include_notes: bool = os.environ.get("SCHOLARRAG_INCLUDE_NOTES", "1") == "1"
    offline: bool = False  # serve from data/raw only, never touch the network


@dataclass(frozen=True)
class ChunkConfig:
    tokenizer_name: str = os.environ.get("SCHOLARRAG_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    chunk_size: int = 400
    overlap: int = 60


DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# bge v1.5 recommends this instruction on short retrieval queries (not on passages).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Retrieval pipelines the eval compares. Each is selectable by config.
RETRIEVAL_MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class RetrievalConfig:
    mode: str = os.environ.get("SCHOLARRAG_RETRIEVAL_MODE", "hybrid_rerank")
    k: int = 5                 # results returned
    candidate_depth: int = 50  # results taken from each of dense / BM25 before fusion
    rrf_k: int = 60            # reciprocal rank fusion constant
    rerank_depth: int = int(os.environ.get("SCHOLARRAG_RERANK_DEPTH", "30"))
    index_dir: Path = DATA / "index"
    embed_model: str = os.environ.get("SCHOLARRAG_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    rerank_model: str = os.environ.get("SCHOLARRAG_RERANK_MODEL", DEFAULT_RERANK_MODEL)
    query_instruction: str = BGE_QUERY_INSTRUCTION
    # Latency (Phase 5). 0 disables a cache.
    query_cache_size: int = int(os.environ.get("SCHOLARRAG_QUERY_CACHE_SIZE", "2048"))
    rerank_cache_size: int = int(os.environ.get("SCHOLARRAG_RERANK_CACHE_SIZE", "100000"))
    # Off by default: even hashed, stored query embeddings are derived from what students typed.
    query_disk_cache: Path | None = (Path(os.environ["SCHOLARRAG_QUERY_DISK_CACHE"])
                                     if os.environ.get("SCHOLARRAG_QUERY_DISK_CACHE") else None)
    device: str | None = os.environ.get("SCHOLARRAG_DEVICE") or None  # None = auto (cuda > mps > cpu)

    def __post_init__(self):
        if self.mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, got {self.mode!r}")
