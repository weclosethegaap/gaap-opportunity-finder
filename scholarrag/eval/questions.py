"""The eval question file: eval/questions.jsonl, one item per line.

{"id": "q001",
 "question": "free summer programs for a 15 year old interested in medicine",
 "gold_opportunities": ["..."],          # exact names from the sheet; [] = not covered
 "reference_answer": "...",
 "category": "single" | "multi" | "unanswerable",
 "aspect": "eligibility" | "cost" | ...,   # optional
 "needs_review": true,                     # set false once a human has checked it
 "source": {...}}                          # how the item was drafted
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

CATEGORIES = ("single", "multi", "unanswerable")


@dataclass
class Question:
    id: str
    question: str
    gold_opportunities: list[str]
    reference_answer: str
    category: str
    needs_review: bool = True
    aspect: str = ""
    source: dict = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v not in ("", None) or k in ("reference_answer",)}


def load_questions(path: Path, known_opportunities: set[str] | None = None) -> list[Question]:
    """Load and validate. Raises ValueError listing every problem at once."""
    items, problems, ids = [], [], set()
    with path.open(encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"line {ln}: invalid JSON ({e})")
                continue
            missing = [k for k in ("id", "question", "gold_opportunities", "category") if k not in d]
            if missing:
                problems.append(f"line {ln}: missing {missing}")
                continue
            if d["id"] in ids:
                problems.append(f"line {ln}: duplicate id {d['id']}")
            ids.add(d["id"])
            if d["category"] not in CATEGORIES:
                problems.append(f"{d['id']}: category must be one of {CATEGORIES}")
            gold = d["gold_opportunities"]
            if d["category"] == "unanswerable" and gold:
                problems.append(f"{d['id']}: unanswerable items must have no gold")
            if d["category"] != "unanswerable" and not gold:
                problems.append(f"{d['id']}: {d['category']} item needs gold opportunities")
            if known_opportunities is not None:
                unknown = [g for g in gold if g not in known_opportunities]
                if unknown:
                    problems.append(f"{d['id']}: gold not in corpus: {unknown}")
            items.append(Question(
                id=d["id"], question=d["question"], gold_opportunities=list(gold),
                reference_answer=d.get("reference_answer", ""), category=d["category"],
                needs_review=bool(d.get("needs_review", True)), aspect=d.get("aspect", ""),
                source=d.get("source", {}), notes=d.get("notes", ""),
            ))
    if problems:
        raise ValueError(f"{path}: {len(problems)} problem(s):\n  " + "\n  ".join(problems))
    return items


def write_questions(items: list[Question], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in items:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
