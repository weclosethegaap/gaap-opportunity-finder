import pytest

from scholarrag.filters import AskFilters, Eligibility, parse_eligibility


@pytest.mark.parametrize("text,expected", [
    ("Girls ages 14-17", Eligibility(14, 17, None, None)),
    ("Ages 13 to 18, any country", Eligibility(13, 18, None, None)),
    ("students 15–17 years old", Eligibility(15, 17, None, None)),
    ("between the ages of 14 and 18", Eligibility(14, 18, None, None)),
    ("16+", Eligibility(16, None, None, None)),
    ("must be 16 or older", Eligibility(16, None, None, None)),
    ("Under 18", Eligibility(None, 17, None, None)),
    ("18 or under at the deadline", Eligibility(None, 18, None, None)),
    ("Middle or high school students", Eligibility(None, None, 6, 12)),
    ("middle and high schoolers", Eligibility(None, None, 6, 12)),
    ("age 17 or younger", Eligibility(None, 17, None, None)),
    ("Grades 9-12", Eligibility(None, None, 9, 12)),
    ("9th through 11th grade", Eligibility(None, None, 9, 11)),
    ("rising 11th graders", Eligibility(None, None, 11, 11)),
    ("High school juniors and seniors", Eligibility(None, None, 11, 12)),
    ("Current high school sophomores", Eligibility(None, None, 10, 10)),
    ("Middle school students", Eligibility(None, None, 6, 8)),
    ("Open to high school students", Eligibility(None, None, 9, 12)),
    ("junior high students", Eligibility(None, None, 7, 9)),   # "junior" here is not 11th grade
    ("17 years old or older", Eligibility(17, None, None, None)),
    ("Girls 13-17 in grades 8-12", Eligibility(13, 17, 8, 12)),
    ("", Eligibility()),
    ("Anyone who loves science", Eligibility()),
    ("Class of 2028", Eligibility()),
])
def test_parse_eligibility(text, expected):
    assert parse_eligibility(text) == expected


def test_parse_ignores_implausible_numbers():
    assert parse_eligibility("$1000-5000 award") == Eligibility()
    assert parse_eligibility("open 2-3 weeks") == Eligibility()


def meta(**kw):
    return {"type": "", "where": "", "who_can_apply": ""} | kw


def test_type_filter():
    p = AskFilters(type="summer program").predicate()
    assert p(meta(type="Summer program"))
    assert p(meta(type="Summer Program (residential)"))
    assert not p(meta(type="Contest"))
    assert p(meta(type=""))  # unknown type is kept


def test_where_filter_keeps_global():
    p = AskFilters(where="Kenya").predicate()
    assert p(meta(where="Kenya, Uganda"))
    assert p(meta(where="Worldwide"))
    assert p(meta(where="Online"))
    assert p(meta(where=""))
    assert not p(meta(where="USA (residential)"))


def test_age_and_grade_filters_are_conservative():
    p = AskFilters(age=15).predicate()
    assert p(meta(who_can_apply="Ages 14-17"))
    assert not p(meta(who_can_apply="Ages 16-18"))
    assert p(meta(who_can_apply="anyone curious"))   # unparseable -> kept
    g = AskFilters(grade=9).predicate()
    assert not g(meta(who_can_apply="High school juniors and seniors"))
    assert g(meta(who_can_apply="Grades 9-12"))


def test_empty_filters_and_used():
    assert AskFilters().predicate() is None and AskFilters().is_empty()
    assert AskFilters(type="Contest", age=14).used() == ["type", "age"]
