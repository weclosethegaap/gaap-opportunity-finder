from pathlib import Path

import pytest

from scholarrag.ingest.cards import card_document, card_text, normalize_url, read_opportunities


def test_reads_rows_and_skips_discontinued(sample_csv):
    res = read_opportunities(sample_csv)
    names = [o.name for o in res.opportunities]
    assert names == ["Stellar Summer Science", "Gone Program", "Blocked Fellowship", "No Link Scholarship"]
    assert [o.name for o in res.discontinued] == ["Old Prize"]
    assert res.opportunities[0].row_number == 2


def test_discontinued_is_case_and_space_insensitive(tmp_path: Path):
    p = tmp_path / "s.csv"
    p.write_text("Opportunity,Link,Status\nA,https://a.org, discontinued \nB,https://b.org,DISCONTINUED\nC,https://c.org,Closed\n")
    res = read_opportunities(p)
    assert [o.name for o in res.opportunities] == ["C"]
    assert len(res.discontinued) == 2


def test_headers_are_tolerant_and_bom_ok(tmp_path: Path):
    p = tmp_path / "s.csv"
    p.write_text("﻿opportunity , WHO CAN  APPLY,link\nA,Girls 13-17,a.org\n", encoding="utf-8")
    opp = read_opportunities(p).opportunities[0]
    assert opp.who_can_apply == "Girls 13-17"
    assert opp.link == "a.org"


def test_missing_required_column_raises(tmp_path: Path):
    p = tmp_path / "s.csv"
    p.write_text("Name,Link\nA,https://a.org\n")
    with pytest.raises(ValueError, match="Opportunity"):
        read_opportunities(p)


def test_duplicates_reported_and_blank_rows_skipped(tmp_path: Path):
    p = tmp_path / "s.csv"
    p.write_text("Opportunity,Link\nA,https://a.org\n,\nA,https://a2.org\n")
    res = read_opportunities(p)
    assert len(res.opportunities) == 2
    assert res.duplicate_names == ["A"]


@pytest.mark.parametrize("raw,expected", [
    ("https://x.org/a", "https://x.org/a"),
    ("  www.x.org ", "https://www.x.org"),
    ("", None),
    ("TBD", None),
    ("ftp://x.org", None),
])
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected


def test_card_text_and_metadata(sample_csv):
    opp = read_opportunities(sample_csv).opportunities[0]
    text = card_text(opp)
    assert text.splitlines()[0] == "Opportunity: Stellar Summer Science"
    assert "Who can apply: Ages 14-17" in text
    assert "Official link: https://stellar.example.org/" in text
    assert "Notes: Verified 2026" in text
    assert "Notes" not in card_text(opp, include_notes=False)

    doc = card_document(opp, "2026-11-30")
    assert doc.metadata["opportunity"] == "Stellar Summer Science"
    assert doc.metadata["source_url"] == "https://stellar.example.org/"
    assert doc.metadata["fetch_date"] == "2026-11-30"
    assert doc.metadata["doc_kind"] == "card"
    assert doc.metadata["type"] == "Summer program"


def test_card_omits_empty_fields(tmp_path: Path):
    p = tmp_path / "s.csv"
    p.write_text("Opportunity,Type,Cost,Link\nA,,Free,https://a.org\n")
    text = card_text(read_opportunities(p).opportunities[0])
    assert "Type:" not in text and "Cost: Free" in text
