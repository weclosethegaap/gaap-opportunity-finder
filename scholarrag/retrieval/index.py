"""Build and load the on-disk index: chunks + FAISS dense vectors (+ BM25 rebuilt on load).

data/index/
  chunks.jsonl   one chunk per line (text, metadata incl. opportunity name and URL)
  dense.faiss    IndexFlatIP over L2-normalised embeddings (row i = chunks.jsonl line i)
  meta.json      models, chunking params, corpus hash, build time

BM25 is rebuilt from chunks.jsonl at load time (well under a second for a few thousand
chunks), which avoids pickling and can never drift from the dense index.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# torch MUST be imported before faiss. Both wheels bundle their own libomp; loading faiss's
# first makes torch's CPU kernels segfault on macOS (seen in the Phase 5 CPU benchmark).
# See also default_dense_backend(). Regression test:
# tests/test_cache_and_bench.py::test_faiss_torch_openmp_no_crash
import torch  # noqa: F401, I001
import faiss
import numpy as np
import os
import platform
from dataclasses import field

from scholarrag.chunking import Chunk, chunk_documents
from scholarrag.documents import read_jsonl
from scholarrag.retrieval.bm25 import BM25Index
from scholarrag.retrieval.models import Embedder
from scholarrag.tokenization import Tokenizer

log = logging.getLogger(__name__)

CHUNKS_FILE, FAISS_FILE, META_FILE = "chunks.jsonl", "dense.faiss", "meta.json"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def default_dense_backend() -> str:
    """'faiss' or 'numpy'. On macOS, faiss and torch each ship their own libomp; running faiss's
    OpenMP search code next to torch aborts with "OMP: Error #15" (and loading faiss first
    segfaults torch). An exact numpy inner product over the same vectors gives identical
    results for a flat index, so macOS uses that. Linux (Docker) uses faiss search."""
    choice = os.environ.get("SCHOLARRAG_DENSE_BACKEND", "auto").lower()
    if choice in ("faiss", "numpy"):
        return choice
    return "numpy" if platform.system() == "Darwin" else "faiss"


@dataclass
class IndexStore:
    chunks: list[Chunk]
    dense: faiss.Index
    bm25: BM25Index
    meta: dict
    dense_backend: str = field(default_factory=default_dense_backend)
    _vectors: np.ndarray | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.chunks)

    def search_dense(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact top-k by inner product. Returns (scores, ids) shaped (1, k) like faiss."""
        q = np.ascontiguousarray(q.reshape(1, -1), dtype=np.float32)
        k = min(k, self.dense.ntotal)
        if self.dense_backend == "faiss":
            return self.dense.search(q, k)
        if self._vectors is None:
            self._vectors = self.dense.reconstruct_n(0, self.dense.ntotal)  # reads vectors; no faiss search
        scores = self._vectors @ q[0]
        top = np.argsort(-scores, kind="stable")[:k]
        return scores[top][None, :].astype(np.float32), top[None, :].astype(np.int64)

    @classmethod
    def load(cls, index_dir: Path) -> "IndexStore":
        missing = [f for f in (CHUNKS_FILE, FAISS_FILE, META_FILE) if not (index_dir / f).exists()]
        if missing:
            raise FileNotFoundError(f"Index at {index_dir} is incomplete (missing {missing}). Run `make index`.")
        meta = json.loads((index_dir / META_FILE).read_text(encoding="utf-8"))
        with (index_dir / CHUNKS_FILE).open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        dense = faiss.read_index(str(index_dir / FAISS_FILE))
        if dense.ntotal != len(chunks):
            raise ValueError(f"Index mismatch: {dense.ntotal} vectors vs {len(chunks)} chunks. Rebuild.")
        return cls(chunks=chunks, dense=dense, bm25=BM25Index([c.text for c in chunks]), meta=meta)

    def check_fresh(self, corpus_path: Path) -> bool:
        """Warn if documents.jsonl changed since the index was built."""
        if not corpus_path.exists():
            return True
        fresh = file_sha256(corpus_path) == self.meta.get("corpus_sha256")
        if not fresh:
            log.warning("%s changed since the index was built; run `make index`.", corpus_path)
        return fresh


def build_index(corpus_path: Path, index_dir: Path, embedder: Embedder, tokenizer: Tokenizer,
                chunk_size: int = 400, overlap: int = 60, show_progress: bool = False) -> dict:
    docs = list(read_jsonl(corpus_path))
    if not docs:
        raise ValueError(f"No documents in {corpus_path}; run `make ingest` first.")
    chunks = chunk_documents(docs, tokenizer, chunk_size, overlap)

    texts = [c.text for c in chunks]
    vecs = np.ascontiguousarray(embedder.encode_passages(texts, show_progress=show_progress),
                                dtype=np.float32)
    if vecs.shape != (len(chunks), embedder.dim):
        raise ValueError(f"Embedder returned shape {vecs.shape}, expected ({len(chunks)}, {embedder.dim})")
    norms = np.linalg.norm(vecs, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embeddings must be L2-normalised for IndexFlatIP cosine search")

    dense = faiss.IndexFlatIP(embedder.dim)
    dense.add(vecs)

    index_dir.mkdir(parents=True, exist_ok=True)
    tmp = index_dir / (CHUNKS_FILE + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(index_dir / CHUNKS_FILE)
    faiss.write_index(dense, str(index_dir / FAISS_FILE))

    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_path": str(corpus_path),
        "corpus_sha256": file_sha256(corpus_path),
        "n_documents": len(docs),
        "n_chunks": len(chunks),
        "n_opportunities": len({d.opportunity for d in docs}),
        "embed_model": embedder.name,
        "dim": embedder.dim,
        "tokenizer": tokenizer.name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "faiss_index": "IndexFlatIP (normalised vectors = cosine)",
    }
    (index_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")  # last: marks complete
    return meta
