"""ScholarRAG HTTP API.

  POST /ask                      stream an answer over server-sent events
  GET  /health                   readiness (index, models, Claude config)
  GET  /opportunities/{name}     sheet details + source pages for one opportunity

Run: uvicorn scholarrag.api.app:app --no-access-log   (or `make serve`)

SSE events from /ask, in order:
  meta     {"request_id", "sources": [{"id","opportunity","official_link","page_url"}]}
  token    {"text"}                         (many)
  replace  {"text"}                         only if Claude declined mid-stream: show this instead
  done     {"request_id","stop_reason","refused","timings":{"retrieval_ms","ttft_ms","total_ms"}}
  error    {"request_id","message"}         on failure; the stream then ends
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Iterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from scholarrag import generation
from scholarrag.config import RetrievalConfig
from scholarrag.filters import AskFilters
from scholarrag.api.privacy_log import log_event, new_request_id, quiet_third_party_loggers
from scholarrag.llm import ClaudeLLM, LLMConfigError, LLMSettings
from scholarrag.logging_utils import setup_logging
from scholarrag.retrieval.retriever import Retriever

log = logging.getLogger("scholarrag.api")

DEADLINE_NOTE = "Dates and rules change every year. Always confirm on the official site."


# ---- request / response models ---------------------------------------------------------

class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str | None = Field(None, max_length=60, description="Opportunity type, e.g. 'Summer program'")
    where: str | None = Field(None, max_length=60, description="Country or region, e.g. 'Kenya'")
    age: int | None = Field(None, ge=10, le=19, description="Student's age")
    grade: int | None = Field(None, ge=5, le=12, description="Student's school grade (US-style 5-12)")


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(..., min_length=1, max_length=1000)
    filters: Filters | None = None


# ---- app state -------------------------------------------------------------------------

@dataclass
class AppState:
    retriever: Retriever | None = None
    llm: ClaudeLLM | None = None
    errors: dict[str, str] = field(default_factory=dict)
    # Embedding/reranker inference isn't guaranteed thread-safe (esp. on MPS/GPU); serialize it.
    # Phase 5 measures whether this matters under load.
    model_lock: threading.Lock = field(default_factory=threading.Lock)
    cards: dict[str, dict] = field(default_factory=dict)  # casefolded name -> card info


def build_cards(retriever: Retriever) -> dict[str, dict]:
    cards: dict[str, dict] = {}
    pages: dict[str, dict[str, str]] = {}
    for c in retriever.store.chunks:
        m = c.metadata
        key = m["opportunity"].casefold()
        if m.get("doc_kind") == "card" and key not in cards:
            text = c.text.split("\n", 1)[-1] if c.text.startswith("Opportunity:") else c.text
            cards[key] = {
                "name": m["opportunity"],
                **{k: m.get(k, "") for k in ("type", "field", "who_can_apply", "where", "cost",
                                             "usual_deadline", "status", "official_link")},
                "card_text": text,
                "sheet_fetch_date": m.get("fetch_date", ""),
            }
        elif m.get("doc_kind") == "page":
            pages.setdefault(key, {})[m.get("source_url", "")] = m.get("fetch_date", "")
    for key, card in cards.items():
        card["source_pages"] = [{"url": u, "fetch_date": d} for u, d in sorted(pages.get(key, {}).items())]
        card["note"] = DEADLINE_NOTE
    return cards


def load_state(cfg: RetrievalConfig | None = None) -> AppState:
    """Load the index and models once, at startup. Failures are recorded, not raised, so
    /health can report them."""
    state = AppState()
    cfg = cfg or RetrievalConfig()
    try:
        state.retriever = Retriever.from_config(cfg)
        state.cards = build_cards(state.retriever)
        # Warm up so the first student doesn't pay model initialisation.
        state.retriever.search("scholarship for high school girls", k=1)
    except Exception as e:  # missing index, model download failure...
        state.errors["retriever"] = f"{type(e).__name__}: {e}"
    try:
        state.llm = ClaudeLLM(LLMSettings.from_env("answer"))
    except LLMConfigError as e:
        state.errors["llm"] = str(e)
    return state


# ---- SSE helpers -----------------------------------------------------------------------

def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_ask(state: AppState, req: AskRequest, request_id: str) -> Iterator[str]:
    t0 = time.perf_counter()
    filters = AskFilters(**(req.filters.model_dump() if req.filters else {}))
    retriever = state.retriever
    timings: dict[str, float] = {}
    chunk_ids: list[str] = []
    stop_reason, refused, n_tokens = None, False, 0
    try:
        stages: dict[str, float] = {}
        with state.model_lock:
            results = retriever.search(req.question, filter_fn=filters.predicate(), timings=stages)
        timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        timings |= {k: round(v, 1) for k, v in stages.items()}  # embed/faiss/bm25/rerank ms
        chunk_ids = [r.chunk.chunk_id for r in results]
        sources = [{k: s[k] for k in ("id", "opportunity", "official_link", "page_url") if k in s}
                   for s in generation.sources_meta(results)]
        yield sse("meta", {"request_id": request_id, "sources": sources})

        for item in generation.stream_answer(state.llm, req.question, results):
            if isinstance(item, generation.Answer):
                stop_reason, refused = item.stop_reason, item.refused
                if item.refused:
                    yield sse("replace", {"text": item.text})
                break
            if "ttft_ms" not in timings:
                timings["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            n_tokens += 1
            yield sse("token", {"text": item})
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        yield sse("done", {"request_id": request_id, "stop_reason": stop_reason, "refused": refused,
                           "timings": timings})
        log_event(event="ask", request_id=request_id, route="/ask", status=200,
                  mode=retriever.cfg.mode, chunk_ids=chunk_ids, n_sources=len(chunk_ids),
                  filters_used=filters.used(), stop_reason=stop_reason, refused=refused,
                  n_tokens_out=n_tokens, **timings)
    except Exception as e:
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        log_event(event="ask_error", request_id=request_id, route="/ask", status=500,
                  error_type=type(e).__name__, chunk_ids=chunk_ids, **timings)
        yield sse("error", {"request_id": request_id,
                            "message": "Sorry, something went wrong. Please try again in a moment."})


# ---- app factory -----------------------------------------------------------------------

def create_app(state: AppState | None = None) -> FastAPI:
    """Pass a prepared `state` in tests; otherwise models load once in the lifespan hook."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(verbose=False)  # handler for our JSON request events under uvicorn
        quiet_third_party_loggers()
        if state is None:
            app.state.scholar = load_state()
        yield

    quiet_third_party_loggers()  # at creation too, so nothing logs bodies/URLs/IPs even pre-startup
    app = FastAPI(title="ScholarRAG", version="0.1.0", lifespan=lifespan,
                  description="Retrieval-augmented advising assistant for GAAP")
    app.state.scholar = state or AppState(errors={"startup": "not loaded yet"})

    origins = [o.strip() for o in os.environ.get("SCHOLARRAG_CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        # A streamed /ask logs its own completion event; this covers everything else,
        # including rejected /ask requests (422 / 503).
        start = time.perf_counter()
        response = await call_next(request)
        if request.url.path != "/ask" or response.status_code != 200:
            route = request.scope.get("route")
            log_event(event="http", method=request.method,
                      route=getattr(route, "path", "unmatched"),  # template, not the raw path
                      status=response.status_code,
                      total_ms=round((time.perf_counter() - start) * 1000, 1))
        return response

    def st(request: Request) -> AppState:
        return request.app.state.scholar

    @app.get("/health")
    def health(request: Request):
        s = st(request)
        body = {
            "status": "ok" if s.retriever and s.llm and not s.errors else "unavailable",
            "retriever": bool(s.retriever),
            "llm_configured": bool(s.llm),
            "errors": s.errors,
        }
        if s.retriever:
            meta = s.retriever.store.meta
            body |= {"mode": s.retriever.cfg.mode, "n_chunks": len(s.retriever.store),
                     "n_opportunities": len(s.cards), "embed_model": meta.get("embed_model"),
                     "index_built_at": meta.get("built_at")}
        if s.llm:
            body["model"] = s.llm.settings.model
        return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)

    @app.get("/opportunities/{name:path}")
    def opportunity(name: str, request: Request):
        s = st(request)
        if not s.retriever:
            raise HTTPException(503, "Index not loaded")
        card = s.cards.get(" ".join(name.split()).casefold())
        if card is None:
            raise HTTPException(404, "No opportunity with that name")
        return card

    @app.post("/ask")
    def ask(req: AskRequest, request: Request):
        s = st(request)
        request_id = new_request_id()
        if not s.retriever or not s.llm:
            log_event(event="ask_unavailable", request_id=request_id, route="/ask", status=503)
            raise HTTPException(503, "The assistant isn't ready yet. Please try again soon.")
        return StreamingResponse(
            stream_ask(s, req, request_id), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": request_id},
        )

    return app


app = create_app()
