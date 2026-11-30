"""CLI: python -m scholarrag.retrieval.build  (chunk + embed data/corpus/documents.jsonl)"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from scholarrag.config import ChunkConfig, IngestConfig, RetrievalConfig
from scholarrag.logging_utils import setup_logging
from scholarrag.retrieval.index import build_index
from scholarrag.retrieval.models import STEmbedder
from scholarrag.tokenization import get_tokenizer

log = logging.getLogger("scholarrag.index")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the dense (FAISS) index; BM25 is built at load time.")
    ap.add_argument("--corpus", type=Path, default=IngestConfig().corpus_path)
    ap.add_argument("--out", type=Path, default=RetrievalConfig().index_dir)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    setup_logging(args.verbose)

    if not args.corpus.exists():
        print(f"{args.corpus} not found. Run `make ingest` first.", file=sys.stderr)
        return 2
    ccfg, rcfg = ChunkConfig(), RetrievalConfig()
    tokenizer = get_tokenizer(ccfg.tokenizer_name, allow_fallback=False)
    t0 = time.perf_counter()
    embedder = STEmbedder(rcfg.embed_model, rcfg.query_instruction)
    log.info("Loaded %s (dim %d) on %s in %.1fs", embedder.name, embedder.dim,
             embedder._model.device, time.perf_counter() - t0)
    t0 = time.perf_counter()
    meta = build_index(args.corpus, args.out, embedder, tokenizer, ccfg.chunk_size, ccfg.overlap,
                       show_progress=sys.stderr.isatty())
    log.info("Embedded %d chunks in %.1fs", meta["n_chunks"], time.perf_counter() - t0)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
