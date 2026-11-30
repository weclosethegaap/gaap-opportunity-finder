"""Draft eval/questions.jsonl with Claude, from the corpus (sheet cards + fetched pages).

Every drafted item has needs_review: true. A human checks the labels and keeps ~150.

  python -m scholarrag.eval.draft --single 120 --multi 60 --unanswerable 20 --yes

Three kinds of item:
- single: one opportunity, drafted from its card + page text (eligibility, cost, how to apply, ...)
- multi: broad questions ("free summer programs for a 15 year old into medicine"); gold is chosen
  from ALL sheet cards, so it reflects the sheet rather than whatever retrieval happens to find
- unanswerable: realistic questions the sheet doesn't cover (tests "say when you don't know")

The user's seed questions are always included. Gold names Claude proposes that aren't exact sheet
names are dropped and the item is flagged in `notes`. The script refuses to overwrite an existing
questions file unless --force is given, so reviewed labels can't be clobbered.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

from scholarrag.config import IngestConfig, ROOT
from scholarrag.documents import Document, read_jsonl
from scholarrag.eval.questions import Question, write_questions
from scholarrag.llm import ClaudeLLM, LLMSettings, ResponseCache
from scholarrag.logging_utils import setup_logging

log = logging.getLogger("scholarrag.draft")

QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
CACHE_DIR = ROOT / "eval" / "cache"

SEED_QUESTIONS = [
    "free summer programs for a 15 year old interested in medicine",
    "scholarships for international students under 18",
    "what does QuestBridge College Prep require",
]
ASPECTS = ["eligibility", "cost", "benefits", "how_to_apply", "deadline", "format_location", "fit"]
PAGE_CHARS_PER_OPP = 8000
SINGLE_BATCH = 5
MULTI_BATCH = 10

DRAFT_SYSTEM = """\
You help build an evaluation set for GAAP's advising assistant. GAAP is a free nonprofit that \
helps girls ages 13 to 17 worldwide find scholarships, fellowships, internships, summer programs \
and contests. Write questions the way real teenage students type them: varied ages (13-17), \
countries, interests and constraints (free only, online, residential, near home, international \
student), sometimes casual, lowercase or with small typos, sometimes with personal context like \
"im 14 and live in Ghana". Never include names, emails or other identifying details.

Reference answers must use only the provided material, be 1-4 sentences, never invent dates or \
amounts, and when a deadline is mentioned say to confirm it on the official site.

Below is GAAP's full opportunity sheet. Opportunity names must be copied exactly as written.

<sheet>
{cards}
</sheet>
"""

_STR = {"type": "string"}
SINGLE_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"opportunity": _STR, "aspect": _STR, "question": _STR,
                       "reference_answer": _STR, "evidence": _STR},
        "required": ["opportunity", "aspect", "question", "reference_answer", "evidence"],
        "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}
MULTI_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": _STR, "gold_opportunities": {"type": "array", "items": _STR},
                       "reference_answer": _STR, "rationale": _STR},
        "required": ["question", "gold_opportunities", "reference_answer", "rationale"],
        "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}


def load_corpus(path: Path) -> tuple[dict[str, Document], dict[str, list[Document]]]:
    cards: dict[str, Document] = {}
    pages: dict[str, list[Document]] = defaultdict(list)
    for d in read_jsonl(path):
        if d.metadata.get("doc_kind") == "card":
            cards[d.opportunity] = d
        else:
            pages[d.opportunity].append(d)
    for v in pages.values():
        v.sort(key=lambda d: d.metadata.get("page_rank", 0))
    return cards, pages


def stratified_sample(cards: dict[str, Document], n: int, rng: random.Random) -> list[str]:
    """Round-robin across Type so every kind of opportunity is represented."""
    by_type: dict[str, list[str]] = defaultdict(list)
    for name, d in cards.items():
        by_type[d.metadata.get("type") or "Other"].append(name)
    for names in by_type.values():
        rng.shuffle(names)
    order = sorted(by_type, key=lambda t: -len(by_type[t]))
    picked: list[str] = []
    while len(picked) < min(n, len(cards)):
        for t in order:
            if by_type[t] and len(picked) < n:
                picked.append(by_type[t].pop())
    # more questions than opportunities: wrap around (different aspects)
    while len(picked) < n and cards:
        picked.append(rng.choice(list(cards)))
    return picked


def opportunity_material(name: str, cards: dict[str, Document], pages: dict[str, list[Document]]) -> str:
    text = cards[name].text
    budget = PAGE_CHARS_PER_OPP
    for p in pages.get(name, []):
        if budget <= 0:
            break
        chunk = p.text[:budget]
        budget -= len(chunk)
        text += f"\n\n[web page: {p.metadata.get('source_url')}]\n{chunk}"
    return f'<opportunity name="{name}">\n{text}\n</opportunity>'


class Drafter:
    def __init__(self, llm: ClaudeLLM, cards: dict[str, Document], pages: dict[str, list[Document]],
                 rng: random.Random):
        self.llm, self.cards, self.pages, self.rng = llm, cards, pages, rng
        self.system = DRAFT_SYSTEM.format(cards="\n\n".join(d.text for d in cards.values()))
        self.names = set(cards)

    def _check_gold(self, gold: list[str]) -> tuple[list[str], list[str]]:
        ok = [g for g in gold if g in self.names]
        bad = [g for g in gold if g not in self.names]
        return list(dict.fromkeys(ok)), bad

    def draft_single(self, n: int) -> list[Question]:
        names = stratified_sample(self.cards, n, self.rng)
        out: list[Question] = []
        for start in range(0, len(names), SINGLE_BATCH):
            batch = names[start:start + SINGLE_BATCH]
            asks = [(nm, ASPECTS[(start + i) % len(ASPECTS)]) for i, nm in enumerate(batch)]
            material = "\n\n".join(opportunity_material(nm, self.cards, self.pages) for nm, _ in asks)
            wanted = "\n".join(f'- "{nm}": a question mainly about {asp}' for nm, asp in asks)
            user = (f"{material}\n\nWrite exactly one student question for each opportunity below, "
                    f"answerable from that opportunity's material above. Do not always use the "
                    f"program's full name; students often shorten it or describe it.\n{wanted}\n\n"
                    f"Put the exact opportunity name in `opportunity` and a short quote from the "
                    f"material that supports the reference answer in `evidence`.")
            res = self.llm.complete(self.system, user, json_schema=SINGLE_SCHEMA, cache_system=True)
            if res.refused:
                log.warning("Drafting refused for batch %s", batch)
                continue
            for item, (asked, _) in zip(res.json()["items"], asks):
                gold, bad = self._check_gold([item["opportunity"]])
                if not gold:  # name came back altered: we know which one we asked for
                    gold = [asked]
                out.append(Question(
                    id="", question=item["question"], gold_opportunities=gold,
                    reference_answer=item["reference_answer"], category="single",
                    aspect=item["aspect"], needs_review=True,
                    source={"method": "claude-draft-single", "model": res.model, "evidence": item["evidence"]},
                    notes=f"dropped unknown gold {bad}" if bad else "",
                ))
        return out

    def draft_multi(self, n: int, seeds: list[str]) -> list[Question]:
        out: list[Question] = []
        remaining = n
        pending_seeds = list(seeds)
        while remaining > 0:
            size = min(MULTI_BATCH, remaining)
            seeds_now, pending_seeds = pending_seeds[:size], pending_seeds[size:]
            seed_txt = ("\nInclude these exact questions among them (label them too):\n"
                        + "\n".join(f"- {s}" for s in seeds_now)) if seeds_now else ""
            avoid = "\n".join(f"- {q.question}" for q in out[-30:])
            user = (f"Write {size} different questions where a student describes what she's looking "
                    f"for (type, field, age or grade, country, cost, format, timing) and more than one "
                    f"sheet opportunity could fit. Vary them a lot. For each, list in "
                    f"gold_opportunities every sheet opportunity that clearly fits based on the sheet, "
                    f"and explain briefly in rationale. Use [] only if nothing fits.{seed_txt}"
                    + (f"\n\nAlready written (don't repeat):\n{avoid}" if avoid else ""))
            res = self.llm.complete(self.system, user, json_schema=MULTI_SCHEMA, cache_system=True)
            if res.refused:
                log.warning("Drafting refused for a multi batch")
                break
            items = res.json()["items"]
            if not items:
                break
            for item in items[:size]:
                gold, bad = self._check_gold(item["gold_opportunities"])
                is_seed = item["question"].strip() in seeds
                category = "multi" if len(gold) != 1 else "single"
                out.append(Question(
                    id="", question=item["question"], gold_opportunities=gold,
                    reference_answer=item["reference_answer"],
                    category=category if gold else "unanswerable", needs_review=True,
                    source={"method": "seed" if is_seed else "claude-draft-multi", "model": res.model,
                            "rationale": item["rationale"]},
                    notes=f"dropped unknown gold {bad}" if bad else "",
                ))
            remaining -= len(items[:size])
        return out

    def draft_unanswerable(self, n: int) -> list[Question]:
        if n <= 0:
            return []
        user = (f"Write {n} realistic student questions that this sheet does NOT answer: "
                f"opportunities for profiles the sheet doesn't serve, fields or countries with no "
                f"match, or questions outside GAAP's scope (essay editing, a specific university's "
                f"admissions, visas). Check the sheet carefully so none of them is covered. Set "
                f"gold_opportunities to [] and write a reference_answer that kindly says GAAP's list "
                f"doesn't cover it and suggests a next step.")
        res = self.llm.complete(self.system, user, json_schema=MULTI_SCHEMA, cache_system=True)
        if res.refused:
            return []
        out = []
        for item in res.json()["items"][:n]:
            gold, bad = self._check_gold(item["gold_opportunities"])
            out.append(Question(
                id="", question=item["question"], gold_opportunities=[],
                reference_answer=item["reference_answer"], category="unanswerable", needs_review=True,
                source={"method": "claude-draft-unanswerable", "model": res.model,
                        "rationale": item["rationale"]},
                notes=f"drafter suggested gold {gold + bad}; check it is really unanswerable" if gold or bad else "",
            ))
        return out


def estimate_calls(n_single: int, n_multi: int, n_unans: int) -> int:
    return -(-n_single // SINGLE_BATCH) + -(-n_multi // MULTI_BATCH) + (1 if n_unans else 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--single", type=int, default=120)
    ap.add_argument("--multi", type=int, default=60)
    ap.add_argument("--unanswerable", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--corpus", type=Path, default=IngestConfig().corpus_path)
    ap.add_argument("--out", type=Path, default=QUESTIONS_PATH)
    ap.add_argument("--force", action="store_true", help="overwrite an existing questions file")
    ap.add_argument("--yes", action="store_true", help="confirm the Claude API calls (they cost money)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    setup_logging(args.verbose)

    if args.out.exists() and not args.force:
        print(f"{args.out} exists (it may hold reviewed labels). Use --force or --out.", file=sys.stderr)
        return 2
    cards, pages = load_corpus(args.corpus)
    calls = estimate_calls(args.single, args.multi, args.unanswerable)
    sheet_tokens = sum(len(d.text) for d in cards.values()) // 4
    print(f"{len(cards)} opportunities. Plan: {args.single} single + {args.multi} multi + "
          f"{args.unanswerable} unanswerable = {calls} Claude calls, each with a ~{sheet_tokens:,}-token "
          f"cached sheet prefix (+ page text for single).")
    if not args.yes:
        print("Re-run with --yes to make the calls.")
        return 1

    llm = ClaudeLLM(LLMSettings.from_env("answer"), cache=ResponseCache(CACHE_DIR / "draft"))
    d = Drafter(llm, cards, pages, random.Random(args.seed))
    items = d.draft_multi(args.multi, SEED_QUESTIONS) + d.draft_single(args.single) + \
        d.draft_unanswerable(args.unanswerable)
    for i, q in enumerate(items, 1):
        q.id = f"q{i:03d}"
    write_questions(items, args.out)
    flagged = sum(bool(q.notes) for q in items)
    by_cat = {c: sum(q.category == c for q in items) for c in ("single", "multi", "unanswerable")}
    print(f"Wrote {len(items)} items to {args.out} {by_cat}; {flagged} flagged in `notes`. "
          f"All have needs_review: true.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
