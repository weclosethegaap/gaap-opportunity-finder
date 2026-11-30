import pytest

from scholarrag.retrieval.fusion import reciprocal_rank_fusion


def test_scores_match_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)


def test_agreement_beats_single_list_top():
    # "x" is #1 in one list only; "y" is #2 in both -> y wins
    order = [d for d, _ in reciprocal_rank_fusion([["x", "y"], ["z", "y"]], k=60)]
    assert order[0] == "y"


def test_item_in_one_list_still_included():
    order = [d for d, _ in reciprocal_rank_fusion([["a"], ["b", "c"]])]
    assert set(order) == {"a", "b", "c"}


def test_ties_are_deterministic():
    # a and b have identical scores; tie broken by best rank, then first appearance
    r1 = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])
    r2 = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])
    assert r1 == r2 and [d for d, _ in r1] == ["a", "b"]


def test_k_controls_top_heaviness():
    small_k = dict(reciprocal_rank_fusion([["a", "b"]], k=0))
    assert small_k["a"] / small_k["b"] == pytest.approx(2.0)


def test_empty_and_bad_k():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)
