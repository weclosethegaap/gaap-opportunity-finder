"""CLI for eyeballing retrieval:

  python -m scholarrag.retrieval.search "free summer programs for a 15 year old in medicine"
  python -m scholarrag.retrieval.search "..." --mode bm25 -k 10
  python -m scholarrag.retrieval.search "..." --compare      # all four modes side by side
"""

from __future__ import annotations

import argparse
import dataclasses
import time

from scholarrag.config import RETRIEVAL_MODES, IngestConfig, RetrievalConfig
from scholarrag.logging_utils import setup_logging
from scholarrag.retrieval.retriever import Retriever, SearchResult


def show(results: list[SearchResult], snippet: int = 160) -> None:
    for n, r in enumerate(results, 1):
        stages = " ".join(f"{k}={v}" for k, v in r.ranks.items())
        text = " ".join(r.chunk.text.split("\n", 1)[-1].split())[:snippet]
        print(f"{n:>2}. [{r.score:7.3f}] {r.opportunity}  ({stages})")
        print(f"     {r.source_url}")
        print(f"     {text}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--mode", choices=RETRIEVAL_MODES)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--compare", action="store_true", help="run every mode")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    setup_logging(args.verbose)

    query = " ".join(args.query)
    cfg = RetrievalConfig()
    if args.mode:
        cfg = dataclasses.replace(cfg, mode=args.mode)
    modes = RETRIEVAL_MODES if args.compare else (cfg.mode,)
    retriever = Retriever.from_config(cfg, modes)
    retriever.store.check_fresh(IngestConfig().corpus_path)
    for mode in modes:
        t0 = time.perf_counter()
        results = retriever.search(query, k=args.k, mode=mode)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\n=== {mode} ({ms:.0f} ms) ===")
        show(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
