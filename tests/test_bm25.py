import numpy as np

from scholarrag.retrieval.bm25 import BM25Index, analyze


def test_analyze():
    assert analyze("Scholarships for the Girls, ages 15-17!") == ["scholarship", "girl", "age", "15", "17"]
    assert analyze("Opportunities") == ["opportunity"]
    assert analyze("class status campus") == ["class", "status", "campus"]  # no over-stemming
    assert analyze("the and of") == []


CORPUS = [
    "Free summer program in medicine for high school girls",
    "Coding competition with cash prizes",
    "Scholarship for international students under 18",
    "Medicine medicine medicine internship at a hospital",
]


def test_ranks_relevant_first_and_drops_zero_overlap():
    idx = BM25Index(CORPUS)
    hits = idx.search("scholarships for international students", depth=10)
    assert hits[0][0] == 2
    assert all(s > 0 for _, s in hits)
    assert 1 not in [i for i, _ in hits]  # no shared terms with the coding doc


def test_allowed_mask_and_depth():
    idx = BM25Index(CORPUS)
    allowed = np.array([True, True, True, False])
    hits = idx.search("medicine", depth=10, allowed=allowed)
    assert [i for i, _ in hits] == [0]
    assert len(idx.search("medicine", depth=1)) == 1


def test_common_terms_still_score():
    """Okapi IDF would be 0 for a term in exactly half the docs; Lucene IDF keeps it positive."""
    idx = BM25Index(["medicine camp", "coding club", "medicine prize", "art fair"])
    assert {i for i, _ in idx.search("medicine", 10)} == {0, 2}
    everywhere = BM25Index(["girls camp", "girls club", "girls prize"])
    assert len(everywhere.search("girls", 10)) == 3


def test_degenerate_inputs():
    assert BM25Index([]).search("anything", 5) == []
    assert BM25Index(CORPUS).search("the of and", 5) == []
    assert BM25Index(["", "medicine"]).search("medicine", 5)[0][0] == 1
