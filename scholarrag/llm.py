"""Claude access for generation, judging and question drafting.

- The API key comes from ANTHROPIC_API_KEY and the model from CLAUDE_MODEL (judge:
  CLAUDE_JUDGE_MODEL, falling back to CLAUDE_MODEL). Nothing is hardcoded.
- Every call streams (avoids HTTP timeouts on long outputs); `complete()` returns the final message.
- On models that support it, server-side refusal fallback is on (CLAUDE_FALLBACKS=off disables it).
- The SDK (anthropic 2.x) sends API version 2026-10-21, which rejects temperature/top_p/top_k,
  so none are sent. Reproducibility comes from saving raw outputs and the on-disk response cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept the server-side `fallbacks` parameter.
FALLBACK_CAPABLE = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
                    "claude-sonnet-5-5"}
DEFAULT_MAX_TOKENS = 16000


class LLMConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMSettings:
    model: str
    effort: str | None = None       # low | medium | high | xhigh | max; None = model default
    fallbacks: bool = False
    max_tokens: int = DEFAULT_MAX_TOKENS

    @classmethod
    def from_env(cls, role: str = "answer") -> "LLMSettings":
        if role == "judge":
            model = os.environ.get("CLAUDE_JUDGE_MODEL") or os.environ.get("CLAUDE_MODEL")
            effort = os.environ.get("CLAUDE_JUDGE_EFFORT") or os.environ.get("CLAUDE_EFFORT")
        else:
            model = os.environ.get("CLAUDE_MODEL")
            effort = os.environ.get("CLAUDE_EFFORT")
        if not model:
            raise LLMConfigError("Set CLAUDE_MODEL (and optionally CLAUDE_JUDGE_MODEL) to a Claude model id.")
        fb = os.environ.get("CLAUDE_FALLBACKS", "default").lower()
        return cls(model=model, effort=effort or None, fallbacks=(fb != "off" and model in FALLBACK_CAPABLE))


@dataclass
class LLMResult:
    text: str
    stop_reason: str | None
    model: str
    usage: dict = field(default_factory=dict)
    request_id: str | None = None
    from_cache: bool = False

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    def json(self) -> Any:
        return json.loads(self.text)


class ResponseCache:
    """Disk cache keyed by the full request, so eval reruns are free and resumable."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def key(params: dict) -> str:
        return hashlib.sha256(json.dumps(params, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def get(self, params: dict) -> LLMResult | None:
        p = self.root / f"{self.key(params)}.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return LLMResult(**d | {"from_cache": True})

    def put(self, params: dict, res: LLMResult) -> None:
        if res.refused or res.stop_reason == "max_tokens":
            return  # don't pin a bad outcome
        p = self.root / f"{self.key(params)}.json"
        with self._lock:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(res) | {"from_cache": False}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(p)


def _usage_dict(usage: Any) -> dict:
    if usage is None:
        return {}
    for attr in ("model_dump", "to_dict"):
        fn = getattr(usage, attr, None)
        if callable(fn):
            try:
                d = fn()
                return {k: v for k, v in d.items() if isinstance(v, (int, float, str)) or v is None}
            except Exception:
                pass
    return {k: getattr(usage, k) for k in ("input_tokens", "output_tokens") if hasattr(usage, k)}


class ClaudeLLM:
    def __init__(self, settings: LLMSettings, client: Any = None, cache: ResponseCache | None = None):
        self.settings = settings
        self.cache = cache
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMConfigError("Set ANTHROPIC_API_KEY to call Claude.")
            import anthropic

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.client = client

    def build_params(self, system: str | list, user: str, json_schema: dict | None = None,
                     max_tokens: int | None = None, cache_system: bool = False) -> dict:
        if cache_system and isinstance(system, str):
            system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        params: dict = {
            "model": self.settings.model,
            "max_tokens": max_tokens or self.settings.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        output_config: dict = {}
        if self.settings.effort:
            output_config["effort"] = self.settings.effort
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if output_config:
            params["output_config"] = output_config
        return params

    @contextmanager
    def _open_stream(self, params: dict):
        if self.settings.fallbacks:
            ctx = self.client.beta.messages.stream(**params, betas=[FALLBACK_BETA], fallbacks="default")
        else:
            ctx = self.client.messages.stream(**params)
        with ctx as stream:
            yield stream

    @staticmethod
    def _result(msg: Any) -> LLMResult:
        text = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", None) == "text")
        return LLMResult(text=text, stop_reason=msg.stop_reason, model=getattr(msg, "model", ""),
                         usage=_usage_dict(getattr(msg, "usage", None)),
                         request_id=getattr(msg, "_request_id", None))

    def complete(self, system: str | list, user: str, json_schema: dict | None = None,
                 max_tokens: int | None = None, cache_system: bool = False) -> LLMResult:
        params = self.build_params(system, user, json_schema, max_tokens, cache_system)
        cache_key = params | {"_fallbacks": self.settings.fallbacks}
        if self.cache is not None:
            hit = self.cache.get(cache_key)
            if hit is not None:
                return hit
        with self._open_stream(params) as stream:
            res = self._result(stream.get_final_message())
        if self.cache is not None:
            self.cache.put(cache_key, res)
        return res

    def stream_text(self, system: str | list, user: str, max_tokens: int | None = None,
                    cache_system: bool = False) -> Iterator[str | LLMResult]:
        """Yield text deltas as they arrive, then the final LLMResult as the last item."""
        params = self.build_params(system, user, None, max_tokens, cache_system)
        with self._open_stream(params) as stream:
            for text in stream.text_stream:
                yield text
            yield self._result(stream.get_final_message())
