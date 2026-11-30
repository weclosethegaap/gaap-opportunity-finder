"""Retriever tests with a deterministic fake embedder and reranker (no model downloads)."""

import dataclasses
import hashlib
import os

import numpy as np
import pytest

from scholarrag.config import RETRIEVAL_MODES, RetrievalConfig
from scholarrag.documents import Document, write_jsonl
from scholarrag.retrieval.bm25 import analyze
from scholarrag.retrieval.index import IndexStore, build_index
from scholarrag.retrieval.retriever import Retriever, unique_opportunities
from scholarrag.tokenization import RegexTokenizer


class FakeEmbedder:
    """Hashed bag of words -> normalised vector. Shares words => higher cosine."""

    name = "fake-embedder"
    dim = 128

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for t in analyze(text):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else np.eye(self.dim, dtype=np.float32)[0]

    def encode_passages(self, texts, show_progress=False):
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text):
        return self._vec(text)


class FakeReranker:
    """Prefers passages mentioning `favourite`; records how many passages it saw."""

    name = "fake-reranker"

    def __init__(self, favourite):
        self.favourite = favourite
        self.seen = 0

    def score(self, query, passages):
        self.seen = len(passages)
        return np.array([10.0 if self.favourite in p else 0.0 for p in passages], dtype=np.float32)


DOCS = [
    ("Med Camp", "Summer program", "Free summer program in medicine and biology for girls aged 15 to 17."),
    ("Code Cup", "Contest", "Coding competition for teens with cash prizes and mentoring."),
    ("Global Scholars", "Scholarship", "Scholarship for international students under 18 studying abroad."),
    ("Hospital Interns", "Internship", "Medicine internship at a hospital for high school students."),
    ("Writers Prize", "Contest", "Creative writing contest for poetry and short stories."),
]


@pytest.fixture
def index_dir(tmp_path):
    docs = [Document(f"d{i}", text, {"opportunity": name, "type": typ, "doc_kind": "page",
                                     "source_url": f"https://ex.org/{i}"})
            for i, (name, typ, text) in enumerate(DOCS)]
    corpus = tmp_path / "documents.jsonl"
    write_jsonl(docs, corpus)
    build_index(corpus, tmp_path / "index", FakeEmbedder(), RegexTokenizer())
    return tmp_path


def make(index_dir, reranker=None, **cfg):
    rcfg = dataclasses.replace(RetrievalConfig(), index_dir=index_dir / "index", **cfg)
    return Retriever(IndexStore.load(rcfg.index_dir), rcfg, FakeEmbedder(), reranker or FakeReranker("zzz"))


def test_index_roundtrip(index_dir):
    store = IndexStore.load(index_dir / "index")
    assert len(store) == 5 and store.dense.ntotal == 5
    assert store.meta["embed_model"] == "fake-embedder" and store.meta["n_opportunities"] == 5
    assert all(c.text.startswith(f"Opportunity: {c.metadata['opportunity']}\n") for c in store.chunks)
    assert all(c.metadata["source_url"].startswith("https://ex.org/") for c in store.chunks)
    assert store.check_fresh(index_dir / "documents.jsonl")


def test_stale_corpus_detected(index_dir):
    store = IndexStore.load(index_dir / "index")
    (index_dir / "documents.jsonl").write_text("changed\n")
    assert not store.check_fresh(index_dir / "documents.jsonl")


def test_missing_index_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make index"):
        IndexStore.load(tmp_path)


@pytest.mark.parametrize("mode", RETRIEVAL_MODES)
def test_every_mode_returns_k_ranked_results(index_dir, mode):
    results = make(index_dir).search("summer program in medicine", k=3, mode=mode)
    assert 1 <= len(results) <= 3
    assert results[0].opportunity in {"Med Camp", "Hospital Interns"}
    stage = {"dense": "dense", "bm25": "bm25", "hybrid": "fused", "hybrid_rerank": "rerank"}[mode]
    assert [r.ranks[stage] for r in results] == list(range(1, len(results) + 1))


def test_dense_exact_match_is_top(index_dir):
    r = make(index_dir).search("creative writing contest poetry short stories", mode="dense", k=1)
    assert r[0].opportunity == "Writers Prize" and r[0].score > 0.7  # name prefix dilutes a bit


def test_hybrid_combines_both_lists(index_dir):
    results = make(index_dir).search("medicine internship hospital", mode="hybrid", k=5)
    top = results[0]
    assert top.opportunity == "Hospital Interns"
    assert "dense" in top.ranks and "bm25" in top.ranks


def test_rerank_reorders_and_respects_depth(index_dir):
    rr = FakeReranker("Writers Prize")
    ret = make(index_dir, reranker=rr, rerank_depth=30)
    # "students" matches several docs; reranker forces Writers Prize up only if it's in the pool
    results = ret.search("contest for students", mode="hybrid_rerank", k=3)
    assert results[0].opportunity == "Writers Prize" and results[0].ranks["rerank"] == 1
    assert rr.seen <= 30

    ret.search("contest for students", mode="hybrid_rerank", k=3, rerank_depth=2)
    assert rr.seen == 2


def test_filter_applies_in_every_mode(index_dir):
    ret = make(index_dir)
    only_contests = lambda m: m["type"] == "Contest"
    for mode in RETRIEVAL_MODES:
        results = ret.search("medicine program for students", k=5, mode=mode, filter_fn=only_contests)
        assert all(r.chunk.metadata["type"] == "Contest" for r in results), mode


def test_unique_opportunities_keeps_order(index_dir):
    results = make(index_dir).search("medicine", mode="hybrid", k=5)
    names = unique_opportunities(results)
    assert len(names) == len(set(names)) and names[0] == results[0].opportunity


def test_errors(index_dir):
    ret = make(index_dir)
    assert ret.search("   ") == []
    with pytest.raises(ValueError):
        ret.search("x", mode="magic")
    with pytest.raises(ValueError):
        RetrievalConfig(mode="magic")
    store = IndexStore.load(index_dir / "index")

    class Other(FakeEmbedder):
        name = "other-model"

    with pytest.raises(ValueError, match="built with"):
        Retriever(store, RetrievalConfig(), Other())
    bm25_only = Retriever(store, RetrievalConfig(mode="bm25"))
    assert bm25_only.search("medicine")  # works without any model
    with pytest.raises(RuntimeError):
        bm25_only.search("medicine", mode="dense")


def test_with_config_shares_models(index_dir):
    ret = make(index_dir)
    other = ret.with_config(mode="bm25", k=2)
    assert other.store is ret.store and other.embedder is ret.embedder
    assert other.cfg.mode == "bm25" and len(other.search("medicine")) <= 2


@pytest.mark.skipif(os.environ.get("SCHOLARRAG_TEST_MODELS") != "1",
                    reason="set SCHOLARRAG_TEST_MODELS=1 to run with the real models")
def test_real_models_end_to_end(tmp_path):
    from scholarrag.config import DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL, BGE_QUERY_INSTRUCTION
    from scholarrag.retrieval.models import CrossEncoderReranker, STEmbedder
    from scholarrag.tokenization import get_tokenizer

    docs = [Document(f"d{i}", text, {"opportunity": name, "type": typ, "doc_kind": "page"})
            for i, (name, typ, text) in enumerate(DOCS)]
    write_jsonl(docs, tmp_path / "docs.jsonl")
    emb = STEmbedder(DEFAULT_EMBED_MODEL, BGE_QUERY_INSTRUCTION)
    build_index(tmp_path / "docs.jsonl", tmp_path / "ix", emb, get_tokenizer(DEFAULT_EMBED_MODEL, False))
    cfg = RetrievalConfig(index_dir=tmp_path / "ix")
    ret = Retriever(IndexStore.load(cfg.index_dir), cfg, emb, CrossEncoderReranker(DEFAULT_RERANK_MODEL))
    for mode in RETRIEVAL_MODES:
        top = ret.search("I want to be a doctor, any free summer camps?", k=1, mode=mode)
        if mode != "bm25":  # BM25 has no lexical overlap with "doctor"/"camps"
            assert top[0].opportunity == "Med Camp", mode
