"""The Document record shared by ingestion, chunking and indexing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def opportunity(self) -> str:
        return self.metadata["opportunity"]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        return cls(doc_id=d["doc_id"], text=d["text"], metadata=d.get("metadata", {}))


def make_doc_id(opportunity: str, kind: str, url: str) -> str:
    return hashlib.sha1(f"{opportunity}|{kind}|{url}".encode()).hexdigest()[:16]


def write_jsonl(docs: Iterable[Document], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(d.to_json() + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_jsonl(path: Path) -> Iterator[Document]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Document.from_dict(json.loads(line))
