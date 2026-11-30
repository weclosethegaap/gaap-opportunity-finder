import pytest

from scholarrag.eval.metrics import (
    citation_url_validity, extract_urls, faithfulness_from_judgement, mean_ci,
    recall_at_k, reciprocal_rank, retrieval_metrics,
)


def test_recall_at_k():
    assert recall_at_k(["A", "B", "C"], ["B", "Z"], 5) == 0.5
    assert recall_at_k(["A", "B", "C"], ["C"], 2) == 0.0
    assert recall_at_k(["a  prize"], ["A Prize"], 1) == 1.0  # case/space-insensitive
    assert recall_at_k(["A"], [], 5) is None


def test_reciprocal_rank():
    assert reciprocal_rank(["A", "B", "C"], ["C", "B"]) == 0.5
    assert reciprocal_rank(["A"], ["Z"]) == 0.0
    assert reciprocal_rank(["A"], []) is None


def test_retrieval_metrics_chunk_vs_distinct():
    # five chunks, but only two opportunities among them (crowding)
    chunks = ["A", "A", "A", "B", "A", "C", "D", "E", "F"]
    m = retrieval_metrics(chunks, ["A", "C", "D"], k=5)
    assert m["recall@5"] == pytest.approx(1 / 3)          # only A is in the first 5 chunks
    assert m["recall@5_distinct"] == pytest.approx(1.0)   # A,B,C,D,E -> all of A,C,D
    assert m["mrr"] == 1.0
    assert m["distinct_in_top5"] == 2


def test_extract_urls():
    text = ("Try [Stellar](https://stellar.org/apply) or see https://x.org/faq. "
            "Also (https://y.org/a), done.")
    assert extract_urls(text) == ["https://stellar.org/apply", "https://x.org/faq", "https://y.org/a"]


def test_citation_url_validity():
    ans = "[A](https://a.org/apply/) and [B](https://made-up.org/)"
    r = citation_url_validity(ans, ["https://a.org/apply", None, "https://b.org/"])
    assert r["invalid_urls"] == ["https://made-up.org/"]
    assert r["url_validity"] == 0.5
    assert citation_url_validity("no links", ["https://a.org"])["url_validity"] is None


def test_faithfulness_is_strict():
    j = {"claims": [
        {"verdict": "supported", "cited_url": "https://a.org", "citation_correct": True},
        {"verdict": "partial", "cited_url": "https://a.org", "citation_correct": False},
        {"verdict": "unsupported", "cited_url": None, "citation_correct": None},
        {"verdict": "supported", "cited_url": None, "citation_correct": None},
    ], "abstained": False}
    m = faithfulness_from_judgement(j)
    assert m["faithfulness"] == 0.5  # partial counts as not supported
    assert (m["n_supported"], m["n_partial"], m["n_unsupported"]) == (2, 1, 1)
    assert m["citation_accuracy"] == 0.5 and m["n_cited_claims"] == 2


def test_no_claims_answer():
    m = faithfulness_from_judgement({"claims": [], "abstained": True})
    assert m["faithfulness"] == 1.0 and m["no_claims"] and m["abstained"]
    assert m["citation_accuracy"] is None


def test_mean_ci():
    r = mean_ci([1.0, 0.0, 1.0, None, 1.0])
    assert r["mean"] == 0.75 and r["n"] == 4 and 0 <= r["lo"] <= 0.75 <= r["hi"] <= 1
    assert mean_ci([None])["mean"] is None
    assert mean_ci([0.5, 0.5]) == {"mean": 0.5, "lo": 0.5, "hi": 0.5, "n": 2}
    assert mean_ci([1.0, 0.0], seed=1) == mean_ci([1.0, 0.0], seed=1)  # reproducible
