import pytest

from scholarrag.chunking import chunk_document, chunk_prefix
from scholarrag.documents import Document
from scholarrag.tokenization import RegexTokenizer

TOK = RegexTokenizer()


def doc(text, name="Stellar Summer Science", url="https://x.org/"):
    return Document("d1", text, {"opportunity": name, "source_url": url, "doc_kind": "page"})


def words(n):
    return " ".join(f"w{i}" for i in range(n))


def test_short_doc_single_chunk_with_prefix():
    chunks = chunk_document(doc("Free for ages 14 to 17."), TOK)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("Opportunity: Stellar Summer Science\n")
    assert chunks[0].text.endswith("Free for ages 14 to 17.")


def test_metadata_keeps_name_and_url():
    c = chunk_document(doc(words(1000)), TOK)
    assert all(x.metadata["opportunity"] == "Stellar Summer Science" for x in c)
    assert all(x.metadata["source_url"] == "https://x.org/" for x in c)
    assert [x.metadata["chunk_index"] for x in c] == list(range(len(c)))
    assert len({x.chunk_id for x in c}) == len(c)


def test_sizes_and_overlap():
    size, overlap = 400, 60
    n_prefix = len(TOK.spans(chunk_prefix("Stellar Summer Science")))
    body_budget = size - n_prefix
    c = chunk_document(doc(words(1000)), TOK, size, overlap)
    assert all(x.n_tokens <= size for x in c)
    assert all(x.n_tokens == len(TOK.spans(x.text)) for x in c)
    # consecutive windows share exactly `overlap` body tokens
    for a, b in zip(c, c[1:]):
        assert b.metadata["token_start"] - a.metadata["token_start"] == body_budget - overlap
        a_body = TOK.spans(a.text)[n_prefix:]
        a_tail = [a.text[s:e] for s, e in a_body][-overlap:]
        b_head = [b.text[s:e] for s, e in TOK.spans(b.text)[n_prefix:]][:overlap]
        assert a_tail == b_head
    # every body token is covered
    last = c[-1]
    assert last.metadata["token_start"] + last.n_tokens - n_prefix == 1000


def test_exact_fit_has_no_empty_tail_chunk():
    n_prefix = len(TOK.spans(chunk_prefix("Stellar Summer Science")))
    c = chunk_document(doc(words(400 - n_prefix)), TOK)
    assert len(c) == 1


def test_card_name_line_not_duplicated():
    card = Document("c1", "Opportunity: Stellar Summer Science\nCost: Free",
                    {"opportunity": "Stellar Summer Science", "doc_kind": "card"})
    c = chunk_document(card, TOK)
    assert c[0].text.count("Opportunity: Stellar Summer Science") == 1


def test_empty_doc_gives_no_chunks():
    assert chunk_document(doc("   "), TOK) == []


def test_bad_config_raises():
    with pytest.raises(ValueError):
        chunk_document(doc(words(10)), TOK, chunk_size=10, overlap=60)
