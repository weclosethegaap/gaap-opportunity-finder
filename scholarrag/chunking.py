"""Token-window chunking (~400 tokens, 60 overlap) with the opportunity name prepended."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

from scholarrag.documents import Document
from scholarrag.tokenization import Tokenizer


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    n_tokens: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def chunk_prefix(opportunity: str) -> str:
    return f"Opportunity: {opportunity}\n"


def chunk_document(doc: Document, tokenizer: Tokenizer, chunk_size: int = 400,
                   overlap: int = 60) -> list[Chunk]:
    """Split one document into overlapping token windows.

    `chunk_size` counts the prepended name line too, so every chunk is <= chunk_size tokens.
    Chunk text is sliced from the original string by character offsets, so no detokenizer
    artifacts creep in.
    """
    name = doc.metadata["opportunity"]
    prefix = chunk_prefix(name)
    body = doc.text
    if body.startswith(prefix):  # card docs already open with the name line
        body = body[len(prefix):]
    body = body.strip()

    spans = tokenizer.spans(body)
    if not spans:
        return []
    budget = chunk_size - len(tokenizer.spans(prefix))
    if budget <= overlap:
        raise ValueError(
            f"chunk_size={chunk_size} leaves {budget} body tokens after the name prefix; "
            f"must exceed overlap={overlap}"
        )
    step = budget - overlap

    windows: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + budget, len(spans))
        windows.append((start, end))
        if end == len(spans):
            break
        start += step

    prefix_tokens = chunk_size - budget
    chunks = []
    for i, (s, e) in enumerate(windows):
        text = prefix + body[spans[s][0]:spans[e - 1][1]]
        meta = dict(doc.metadata)
        meta.update(chunk_index=i, n_chunks=len(windows), token_start=s)
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}:{i}",
            doc_id=doc.doc_id,
            text=text,
            n_tokens=prefix_tokens + (e - s),
            metadata=meta,
        ))
    return chunks


def chunk_documents(docs: Iterable[Document], tokenizer: Tokenizer, chunk_size: int = 400,
                    overlap: int = 60) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, tokenizer, chunk_size, overlap))
    return out
