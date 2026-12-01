import numpy as np
import pytest

from scholarrag import bench
from scholarrag.retrieval.cache import CachedEmbedder, CachedReranker, LRUCache
from scholarrag.retrieval.index import IndexStore
from scholarrag.retrieval.retriever import Retriever
from tests.test_retrieval import FakeEmbedder, FakeReranker, index_dir, make  # noqa: F401


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        self.calls = 0

    def encode_query(self, text):
        self.calls += 1
        return super().encode_query(text)


class CountingReranker(FakeReranker):
    def __init__(self):
        super().__init__("Med Camp")
        self.pairs = 0

    def score(self, query, passages):
        self.pairs += len(passages)
        return super().score(query, passages)


def test_lru_eviction_and_stats():
    c = LRUCache(2)
    c.put("a", 1); c.put("b", 2)
    assert c.get("a") == 1          # a is now most recent
    c.put("c", 3)                   # evicts b
    assert c.get("b") is None and c.get("c") == 3 and len(c) == 2
    assert c.stats()["hits"] == 2 and c.stats()["misses"] == 1
    off = LRUCache(0); off.put("x", 1)
    assert off.get("x") is None


def test_cached_embedder_hits_and_normalizes():
    inner = CountingEmbedder()
    emb = CachedEmbedder(inner, maxsize=10)
    v1 = emb.encode_query("free  summer\nprograms")
    v2 = emb.encode_query("free summer programs")
    assert inner.calls == 1 and np.array_equal(v1, v2)
    assert not v1.flags.writeable
    emb.encode_query("Free summer programs")  # case is NOT folded
    assert inner.calls == 2
    assert emb.stats()["hits"] == 1


def test_disk_cache_survives_restart_and_stores_no_text(tmp_path):
    q = "I'm Amina, 15, looking for medicine camps"
    a = CachedEmbedder(CountingEmbedder(), disk_dir=tmp_path)
    v = a.encode_query(q)
    inner2 = CountingEmbedder()
    b = CachedEmbedder(inner2, disk_dir=tmp_path)
    assert np.array_equal(b.encode_query(q), v) and inner2.calls == 0 and b.stats()["disk_hits"] == 1
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files and all("Amina" not in p.name and "medicine" not in p.name for p in files)
    assert all(b"Amina" not in p.read_bytes() for p in files)


def test_disk_cache_keyed_by_model(tmp_path):
    CachedEmbedder(CountingEmbedder(), disk_dir=tmp_path).encode_query("q")

    class Other(CountingEmbedder):
        name = "other-model"

    other = Other()
    CachedEmbedder(other, disk_dir=tmp_path).encode_query("q")
    assert other.calls == 1  # different model -> no stale hit


def test_cached_reranker_scores_only_new_pairs():
    inner = CountingReranker()
    rr = CachedReranker(inner)
    passages = ["Med Camp is free", "Code Cup", "Writers"]
    s1 = rr.score("q", passages)
    s2 = rr.score("q", ["Writers", "Med Camp is free", "New passage"])
    assert inner.pairs == 4  # 3 + only the new one
    assert s2[1] == s1[0] and s2[0] == s1[2]  # order preserved
    rr.score("different q", passages)
    assert inner.pairs == 7


def test_retriever_results_identical_with_caches(index_dir):  # noqa: F811
    plain = make(index_dir)
    store = IndexStore.load(index_dir / "index")
    cached = Retriever(store, plain.cfg, CachedEmbedder(FakeEmbedder()), CachedReranker(FakeReranker("zzz")))
    for q in ["summer program in medicine", "contest for students", "summer program in medicine"]:
        a = [(r.chunk.chunk_id, round(r.score, 6)) for r in plain.search(q, mode="hybrid_rerank")]
        b = [(r.chunk.chunk_id, round(r.score, 6)) for r in cached.search(q, mode="hybrid_rerank")]
        assert a == b


def test_stage_timings(index_dir):  # noqa: F811
    t = {}
    make(index_dir).search("medicine", mode="hybrid_rerank", timings=t)
    assert set(t) == {"embed_ms", "faiss_ms", "bm25_ms", "rerank_ms"} and all(v >= 0 for v in t.values())


def test_from_config_wraps_caches(index_dir, monkeypatch):  # noqa: F811
    import dataclasses
    from scholarrag.config import RetrievalConfig
    from scholarrag.retrieval import retriever as rmod

    monkeypatch.setattr(rmod, "STEmbedder", lambda *a, **k: FakeEmbedder())
    monkeypatch.setattr(rmod, "CrossEncoderReranker", lambda *a, **k: FakeReranker("x"))
    cfg = dataclasses.replace(RetrievalConfig(), index_dir=index_dir / "index")
    r = Retriever.from_config(cfg)
    assert isinstance(r.embedder, CachedEmbedder) and isinstance(r.reranker, CachedReranker)
    r0 = Retriever.from_config(dataclasses.replace(cfg, query_cache_size=0, rerank_cache_size=0))
    assert isinstance(r0.embedder, FakeEmbedder) and isinstance(r0.reranker, FakeReranker)


def test_numpy_dense_backend_is_exact(index_dir):  # noqa: F811
    store = IndexStore.load(index_dir / "index")
    store.dense_backend = "numpy"
    q = FakeEmbedder().encode_query("summer program in medicine")
    scores, ids = store.search_dense(q, 3)
    vecs = store.dense.reconstruct_n(0, store.dense.ntotal)
    expected = np.argsort(-(vecs @ q), kind="stable")[:3]
    assert ids.shape == (1, 3) and list(ids[0]) == list(expected)
    assert np.allclose(scores[0], (vecs @ q)[expected])
    assert store.search_dense(q, 999)[1].shape[1] == store.dense.ntotal  # k capped


def test_faiss_torch_openmp_no_crash():
    """faiss and torch each bundle libomp; loading faiss first made torch's CPU kernels segfault
    on macOS. Importing via our index module must load torch first. Runs in a subprocess so a
    crash fails the test instead of killing pytest."""
    import subprocess
    import sys

    # Mirrors production: dense search through IndexStore (default backend for this OS) in
    # worker threads, as /ask does, interleaved with torch CPU work, as the models do.
    code = (
        "import threading\n"
        "from scholarrag.retrieval.index import IndexStore\n"
        "from scholarrag.retrieval.bm25 import BM25Index\n"
        "import faiss, numpy as np, torch\n"
        "x = np.random.rand(3000, 384).astype('float32'); x /= np.linalg.norm(x, axis=1, keepdims=True)\n"
        "ix = faiss.IndexFlatIP(384); ix.add(x)\n"
        "store = IndexStore(chunks=[], dense=ix, bm25=BM25Index([]), meta={})\n"
        "def work():\n"
        "    for _ in range(10):\n"
        "        store.search_dense(x[0], 50)\n"
        "        t = torch.randn(32, 256, 384); torch.nn.functional.layer_norm(t, (384,)); (t @ t.transpose(1, 2)).sum()\n"
        "ts = [threading.Thread(target=work) for _ in range(3)]\n"
        "[t.start() for t in ts]; [t.join() for t in ts]; work()\n"
        "print('ok', store.dense_backend)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=bench.ROOT, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


# ---- benchmark helpers -------------------------------------------------------------------

def test_percentiles_and_summary():
    recs = [{"total_ms": float(x), "ttft_ms": x / 2, "pass": 1} for x in range(1, 101)]
    s = bench.summarize(recs)
    assert s["total_ms_p50"] == 50.5 and s["total_ms_p95"] == pytest.approx(95.05, abs=0.1)
    assert s["rerank_ms_p50"] is None and s["n"] == 100


def test_time_stream_parses_sse():
    from scholarrag.api.app import sse
    events = [sse("meta", {"sources": []}), sse("token", {"text": "Hi"}), sse("token", {"text": "!"}),
              sse("done", {"stop_reason": "end_turn", "timings": {"retrieval_ms": 12.0, "rerank_ms": 9.0}})]
    # arbitrary chunk boundaries, as over HTTP
    blob = "".join(events)
    rec = bench.time_stream(iter([blob[:7], blob[7:50], blob[50:]]))
    assert rec["retrieval_ms"] == 12.0 and rec["rerank_ms"] == 9.0 and rec["stop_reason"] == "end_turn"
    assert 0 <= rec["ttft_ms"] <= rec["total_ms"]


def test_render_table():
    r = {"label": "x", "info": {"llm": "stub"}, "summary": {"1": bench.summarize([{"total_ms": 5.0}]),
                                                         "2": bench.summarize([{"total_ms": 1.0}])}}
    t = bench.render_table([r])
    assert "| x | stub | cold | 1 | 5.0 |" in t and "| x | stub | repeat |" in t


def test_load_questions_distinct(tmp_path):
    p = tmp_path / "q.txt"
    p.write_text("# comment\na\nb\na\n\nc\n")
    assert bench.load_questions(10, p) == ["a", "b", "c"]
    bundled = bench.ROOT / "eval" / "bench_questions.txt"
    assert len(bench.load_questions(100, bundled)) == 100  # 100 distinct questions
