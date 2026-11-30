"""Claude-as-judge for answer faithfulness and citation accuracy, with a strict rubric and
per-claim reasons saved for audit."""

from __future__ import annotations

from typing import Sequence

from scholarrag.generation import format_sources
from scholarrag.llm import ClaudeLLM
from scholarrag.retrieval.retriever import SearchResult

JUDGE_VERSION = "2026-11-30.1"

JUDGE_SYSTEM = """\
You are a strict fact-checker for an assistant that advises teenage girls about scholarships, \
programs and contests. You receive SOURCES (the only allowed evidence) and an ANSWER. Check every \
factual claim in the ANSWER against the SOURCES only. Outside knowledge does not count: a claim \
that is true in the real world but not stated in the SOURCES is unsupported.

1. Split the ANSWER into atomic factual claims about opportunities: eligibility (age, grade, \
gender, citizenship, location), cost, awards and amounts, dates and deadlines, what participants \
get, format, how to apply, and which link belongs to which opportunity. One fact per claim. \
Skip greetings, encouragement, generic advice ("check the official site", "start early") and \
statements that information is unavailable.
2. Give each claim a verdict:
   - "supported": a source states it. Paraphrase is fine; added specifics are not.
   - "partial": a source supports part of it, but the claim adds specifics, generalizes, or \
changes a qualifier (for example "usually" becomes "always", or a range is narrowed).
   - "unsupported": no source states it, or a source contradicts it.
   Attributing a fact to a different opportunity than the one its source is about is \
"unsupported". Each source's header names its opportunity; a source with a "related page" note \
may describe a different program.
3. If a claim is tied to a link in the ANSWER (the opportunity's Markdown link or a URL next to \
it), put that URL in cited_url. Set citation_correct to true only if a source whose page_url or \
official_link matches that URL, or a source for the same opportunity, supports the claim. \
Otherwise use false. If no link is tied to the claim, cited_url and citation_correct are null.
4. Set abstained to true if the ANSWER says the sources or GAAP's list don't cover the main question.

Be literal and strict. In each reason, name the source id(s) you relied on, in one short sentence.\
"""

_NULLABLE_STR = {"anyOf": [{"type": "string"}, {"type": "null"}]}
_NULLABLE_BOOL = {"anyOf": [{"type": "boolean"}, {"type": "null"}]}

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["supported", "partial", "unsupported"]},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                    "cited_url": _NULLABLE_STR,
                    "citation_correct": _NULLABLE_BOOL,
                    "reason": {"type": "string"},
                },
                "required": ["claim", "verdict", "source_ids", "cited_url", "citation_correct", "reason"],
                "additionalProperties": False,
            },
        },
        "abstained": {"type": "boolean"},
    },
    "required": ["claims", "abstained"],
    "additionalProperties": False,
}


def build_judge_message(question: str, answer: str, results: Sequence[SearchResult]) -> str:
    return (f"{format_sources(results)}\n\n<question>\n{question}\n</question>\n\n"
            f"<answer>\n{answer}\n</answer>")


def judge_answer(llm: ClaudeLLM, question: str, answer: str, results: Sequence[SearchResult]) -> dict:
    """Return the judge's JSON: {"claims": [...], "abstained": bool}, plus bookkeeping."""
    res = llm.complete(JUDGE_SYSTEM, build_judge_message(question, answer, results),
                       json_schema=JUDGE_SCHEMA, cache_system=True)
    if res.refused or not res.text.strip():
        return {"claims": [], "abstained": False, "judge_error": f"judge stop_reason={res.stop_reason}",
                "judge_model": res.model}
    out = res.json()
    out["judge_model"] = res.model
    out["judge_usage"] = res.usage
    return out
