"""Request filters for /ask: opportunity type, where, and the student's age or grade.

Age and grade limits are parsed from the sheet's free-text "Who can apply" column. The rule is
conservative: an opportunity is only filtered OUT when its text clearly excludes the student.
Unparseable or blank eligibility is kept (the model still sees the text and can explain it).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

# ---- eligibility parsing ---------------------------------------------------------------

_DASH = r"\s*(?:-|–|—|to|through|thru)\s*"
_ORD = r"(?:st|nd|rd|th)?"
_AGE_RANGE = [
    re.compile(rf"\bages?\s*(\d{{1,2}}){_DASH}(\d{{1,2}})\b"),
    re.compile(rf"\b(\d{{1,2}}){_DASH}(\d{{1,2}})\s*(?:years?|yrs?|y/?o)\b"),
    re.compile(rf"\bbetween\s*(?:the\s*ages?\s*of\s*)?(\d{{1,2}})\s*and\s*(\d{{1,2}})\b"),
    re.compile(rf"\b(?:girls|students|teens|youth|young women)\s*(?:aged?\s*)?(\d{{1,2}}){_DASH}(\d{{1,2}})\b"),
]
_AGE_MIN = [re.compile(r"\b(?:ages?\s*)?(\d{1,2})\s*\+"),
            re.compile(r"\b(\d{1,2})\s*(?:years?\s*(?:old\s*)?)?(?:or|and)\s*(?:older|over|up)\b"),
            re.compile(r"\b(?:at least|minimum age of)\s*(\d{1,2})\b")]
_AGE_MAX = [re.compile(r"\bunder\s*(?:the\s*age\s*of\s*)?(\d{1,2})\b"),
            re.compile(r"\b(?:up to|maximum age(?: of)?|no older than)\s*(?:age\s*)?(\d{1,2})\b"),
            re.compile(r"\b(\d{1,2})\s*(?:or|and)\s*(?:under|younger)\b")]
_GRADE_RANGE = [
    re.compile(rf"\bgrades?\s*(\d{{1,2}}){_ORD}{_DASH}(\d{{1,2}}){_ORD}\b"),
    re.compile(rf"\b(\d{{1,2}}){_ORD}{_DASH}(\d{{1,2}}){_ORD}\s*grade(?:rs|s)?\b"),
]
_GRADE_ONE = [re.compile(rf"\b(\d{{1,2}}){_ORD}\s*grade(?:rs?)?\b"), re.compile(r"\bgrade\s*(\d{1,2})\b")]
_YEAR_WORDS = {"freshm": 9, "sophomore": 10, "junior": 11, "senior": 12}
_BANDS = {"middle school": (6, 8), "junior high": (7, 9), "high school": (9, 12),
          "secondary school": (6, 12)}


@dataclass(frozen=True)
class Eligibility:
    min_age: int | None = None
    max_age: int | None = None
    min_grade: int | None = None
    max_grade: int | None = None

    def allows_age(self, age: int) -> bool:
        return not ((self.min_age is not None and age < self.min_age)
                    or (self.max_age is not None and age > self.max_age))

    def allows_grade(self, grade: int) -> bool:
        return not ((self.min_grade is not None and grade < self.min_grade)
                    or (self.max_grade is not None and grade > self.max_grade))


def _plausible_age(n: int) -> bool:
    return 8 <= n <= 30


@lru_cache(maxsize=4096)
def parse_eligibility(text: str) -> Eligibility:
    t = " ".join((text or "").lower().split())
    if not t:
        return Eligibility()
    lo_age = hi_age = lo_g = hi_g = None

    for rx in _AGE_RANGE:
        if m := rx.search(t):
            a, b = int(m.group(1)), int(m.group(2))
            if _plausible_age(a) and _plausible_age(b) and a <= b:
                lo_age, hi_age = a, b
                break
    if lo_age is None:
        for rx in _AGE_MIN:
            if (m := rx.search(t)) and _plausible_age(int(m.group(1))):
                lo_age = int(m.group(1))
                break
    if hi_age is None:
        for rx in _AGE_MAX:
            if (m := rx.search(t)) and _plausible_age(int(m.group(1))):
                n = int(m.group(1))
                # "under 18" means up to 17; "18 or under" means up to 18
                hi_age = n - 1 if m.group(0).lstrip().startswith("under") else n
                break

    for rx in _GRADE_RANGE:
        if m := rx.search(t):
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= b <= 12:
                lo_g, hi_g = a, b
                break
    if lo_g is None:
        grades = [int(m.group(1)) for rx in _GRADE_ONE for m in rx.finditer(t) if 1 <= int(m.group(1)) <= 12]
        grades += [g for w, g in _YEAR_WORDS.items()
                   if re.search(rf"\b{w}", t) and not re.search(rf"\b{w}\w*\s+high\b", t)]
        if grades:
            lo_g, hi_g = min(grades), max(grades)
    if lo_g is None and re.search(r"\bmiddle\s+(?:or|and|&)\s+high\s+school(?:s|ers?)?\b", t):
        lo_g, hi_g = 6, 12
    if lo_g is None:
        for phrase, (a, b) in _BANDS.items():
            if phrase in t:
                lo_g = a if lo_g is None else min(lo_g, a)
                hi_g = b if hi_g is None else max(hi_g, b)
    return Eligibility(lo_age, hi_age, lo_g, hi_g)


# ---- request filters -------------------------------------------------------------------

GLOBAL_WHERE = ("worldwide", "global", "international", "online", "virtual", "remote",
                "anywhere", "any country", "all countries")


def _fold(s: str) -> str:
    return " ".join((s or "").casefold().split())


@dataclass(frozen=True)
class AskFilters:
    type: str | None = None
    where: str | None = None
    age: int | None = None
    grade: int | None = None

    def is_empty(self) -> bool:
        return not (self.type or self.where or self.age is not None or self.grade is not None)

    def used(self) -> list[str]:
        """Which filters were set (names only: values may identify a student, so never log them)."""
        return [k for k in ("type", "where", "age", "grade") if getattr(self, k) not in (None, "")]

    def predicate(self) -> Callable[[dict], bool] | None:
        if self.is_empty():
            return None
        want_type, want_where = _fold(self.type or ""), _fold(self.where or "")

        def ok(meta: dict) -> bool:
            if want_type:
                t = _fold(meta.get("type", ""))
                if t and want_type not in t and t not in want_type:
                    return False
            if want_where:
                w = _fold(meta.get("where", ""))
                if w and want_where not in w and not any(g in w for g in GLOBAL_WHERE):
                    return False
            if self.age is not None or self.grade is not None:
                e = parse_eligibility(meta.get("who_can_apply", ""))
                if self.age is not None and not e.allows_age(self.age):
                    return False
                if self.grade is not None and not e.allows_grade(self.grade):
                    return False
            return True

        return ok
