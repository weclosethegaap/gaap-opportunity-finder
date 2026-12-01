"""Privacy-safe request logging. Users are minors.

Only these fields are ever written: an anonymous random request id, timings, retrieval chunk
ids, counts, the retrieval mode, which filter *names* were used, HTTP method/route/status and a
stop reason. Never question text, answer text, filter values (age, grade, country), names,
emails or client IPs. `log_event` drops any field not on the allowlist, so a future caller
can't leak something by accident.
"""

from __future__ import annotations

import json
import logging
import time
import uuid

ALLOWED_FIELDS = frozenset({
    "event", "request_id", "route", "method", "status", "mode",
    "retrieval_ms", "ttft_ms", "total_ms", "embed_ms", "faiss_ms", "bm25_ms", "rerank_ms",
    "n_sources", "chunk_ids",
    "filters_used", "stop_reason", "refused", "error_type", "n_tokens_out",
})

log = logging.getLogger("scholarrag.requests")


def new_request_id() -> str:
    return uuid.uuid4().hex  # random, not derived from anything about the user


def log_event(**fields) -> dict:
    dropped = sorted(set(fields) - ALLOWED_FIELDS)
    record = {k: v for k, v in fields.items() if k in ALLOWED_FIELDS}
    record["ts"] = round(time.time(), 3)
    if dropped:
        record["dropped_fields"] = dropped  # names only, never values
    log.info(json.dumps(record, sort_keys=True))
    return record


def quiet_third_party_loggers() -> None:
    """SDK debug logs can include request bodies (i.e. the question). Keep them at WARNING."""
    for name in ("anthropic", "httpx", "httpx2", "httpcore", "uvicorn.access"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").disabled = True  # access logs include client IPs
