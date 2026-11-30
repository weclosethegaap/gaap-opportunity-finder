"""Token spans for chunking and counting.

We count tokens with the embedding model's own tokenizer (bge-small, WordPiece) so a
"400-token chunk" means 400 tokens to the model that embeds it. Claude's tokenizer
counts differently; use the Claude token-counting endpoint if you need those numbers.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Protocol

log = logging.getLogger(__name__)

Span = tuple[int, int]


class Tokenizer(Protocol):
    name: str

    def spans(self, text: str) -> list[Span]: ...


class RegexTokenizer:
    """Offline approximation: words and punctuation. Used in tests and as a fallback."""

    name = "regex-approx"
    _rx = re.compile(r"\w+|[^\w\s]")

    def spans(self, text: str) -> list[Span]:
        return [m.span() for m in self._rx.finditer(text)]


class HFTokenizer:
    def __init__(self, model_name: str):
        from transformers import AutoTokenizer

        self.name = model_name
        self._tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self._tok.model_max_length = 10**9  # we only count/slice here; no truncation warnings

    def spans(self, text: str) -> list[Span]:
        if not text:
            return []
        enc = self._tok(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False)
        return [tuple(s) for s in enc["offset_mapping"] if s[1] > s[0]]


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str, allow_fallback: bool = True) -> Tokenizer:
    try:
        return HFTokenizer(model_name)
    except Exception as e:  # offline, no cache
        if not allow_fallback:
            raise
        log.warning("Could not load tokenizer %s (%s); using regex approximation", model_name, e)
        return RegexTokenizer()
