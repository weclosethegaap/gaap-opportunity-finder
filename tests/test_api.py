"""API tests: fake embedder/reranker (from test_retrieval) and a fake streaming Claude."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from scholarrag import generation
from scholarrag.api.app import AppState, build_cards, create_app
from scholarrag.api.privacy_log import log_event
from scholarrag.config import RetrievalConfig
from scholarrag.documents import Document, write_jsonl
from scholarrag.llm import LLMResult, LLMSettings
from scholarrag.retrieval.index import IndexStore, build_index
from scholarrag.retrieval.retriever import Retriever
from scholarrag.tokenization import RegexTokenizer
from tests.test_retrieval import FakeEmbedder, FakeReranker

OPPS = [
    # name, type, where, who can apply, text
    ("Med Camp", "Summer program", "USA (residential)", "Girls ages 15-17",
     "Free summer program in medicine and biology. Housing included."),
    ("Junior Med Camp", "Summer program", "Online", "Ages 13-14",
     "Online medicine summer program for younger students."),
    ("Code Cup", "Contest", "Worldwide", "Grades 9-12",
     "Coding competition for teens with cash prizes."),
    ("Kenya STEM Fellowship", "Fellowship", "Kenya", "Ages 15-18",
     "STEM fellowship with mentoring for students in Kenya."),
]


class FakeStreamingLLM:
    def __init__(self, text="[Med Camp](https://ex.org/med-camp) is a free summer program.",
                 stop_reason="end_turn", fail=False):
        self.settings = LLMSettings(model="fake-model")
        self.text, self.stop_reason, self.fail = text, stop_reason, fail
        self.calls = []

    def stream_text(self, system, user, max_tokens=None, cache_system=False):
        self.calls.append({"system": system, "user": user})
        if self.fail:
            raise RuntimeError("upstream exploded with the question text inside")
        for i in range(0, len(self.text), 8):
            yield self.text[i:i + 8]
        yield LLMResult(self.text, self.stop_reason, "fake-model")


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    docs = []
    for i, (name, typ, where, who, text) in enumerate(OPPS):
        slug = name.lower().replace(" ", "-")
        base = {"opportunity": name, "type": typ, "where": where, "who_can_apply": who,
                "official_link": f"https://ex.org/{slug}", "cost": "Free", "usual_deadline": "March",
                "status": "Open", "field": "STEM"}
        docs.append(Document(f"c{i}", f"Opportunity: {name}\nType: {typ}\nWho can apply: {who}\nWhere: {where}",
                             base | {"doc_kind": "card", "source_url": base["official_link"], "fetch_date": "2026-11-30"}))
        docs.append(Document(f"p{i}", text, base | {"doc_kind": "page", "page_rank": 0,
                                                     "source_url": f"https://ex.org/{slug}/about",
                                                     "fetch_date": "2026-11-29", "under_sheet_path": True}))
    write_jsonl(docs, tmp / "documents.jsonl")
    build_index(tmp / "documents.jsonl", tmp / "index", FakeEmbedder(), RegexTokenizer())
    cfg = RetrievalConfig(index_dir=tmp / "index", k=5)
    return Retriever(IndexStore.load(cfg.index_dir), cfg, FakeEmbedder(), FakeReranker("zzz"))


def client_for(retriever, llm=None, errors=None):
    state = AppState(retriever=retriever, llm=llm or FakeStreamingLLM(), errors=errors or {})
    if retriever:
        state.cards = build_cards(retriever)
    return TestClient(create_app(state))


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


# ---- /health ---------------------------------------------------------------------------

def test_health_ok(retriever):
    r = client_for(retriever).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_opportunities"] == 4 and body["model"] == "fake-model"
    assert body["mode"] == "hybrid_rerank" and body["embed_model"] == "fake-embedder"


def test_health_unavailable():
    r = TestClient(create_app(AppState(errors={"llm": "Set CLAUDE_MODEL"}))).get("/health")
    assert r.status_code == 503 and r.json()["errors"]["llm"] == "Set CLAUDE_MODEL"


# ---- /opportunities --------------------------------------------------------------------

def test_opportunity_lookup(retriever):
    c = client_for(retriever)
    r = c.get("/opportunities/med camp")  # case-insensitive
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "Med Camp" and body["official_link"] == "https://ex.org/med-camp"
    assert body["who_can_apply"] == "Girls ages 15-17"
    assert body["source_pages"] == [{"url": "https://ex.org/med-camp/about", "fetch_date": "2026-11-29"}]
    assert "confirm" in body["note"]
    assert c.get("/opportunities/Kenya%20STEM%20Fellowship").json()["where"] == "Kenya"
    assert c.get("/opportunities/Nope").status_code == 404


# ---- /ask ------------------------------------------------------------------------------

def test_ask_streams_meta_tokens_done(retriever):
    llm = FakeStreamingLLM()
    r = client_for(retriever, llm).post("/ask", json={"question": "free medicine summer program"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "done" and kinds.count("token") > 1
    meta, done = events[0][1], events[-1][1]
    assert meta["request_id"] == done["request_id"] == r.headers["x-request-id"]
    assert meta["sources"][0]["id"] == "S1" and meta["sources"][0]["official_link"].startswith("https://ex.org/")
    assert "".join(d["text"] for e, d in events if e == "token") == llm.text
    assert done["stop_reason"] == "end_turn" and not done["refused"]
    t = done["timings"]
    assert t["retrieval_ms"] <= t["ttft_ms"] <= t["total_ms"]
    # Claude got the system prompt and the sources
    assert llm.calls[0]["system"] == generation.SYSTEM_PROMPT
    assert "<sources>" in llm.calls[0]["user"] and "free medicine summer program" in llm.calls[0]["user"]


def sources_for(retriever, filters, question="summer program medicine coding fellowship"):
    r = client_for(retriever).post("/ask", json={"question": question, "filters": filters})
    assert r.status_code == 200
    return {s["opportunity"] for s in parse_sse(r.text)[0][1]["sources"]}


def test_ask_filters(retriever):
    assert sources_for(retriever, {"type": "summer program"}) <= {"Med Camp", "Junior Med Camp"}
    assert sources_for(retriever, {"age": 13}) == {"Junior Med Camp", "Code Cup"}  # Code Cup: grade-only rule
    assert "Med Camp" not in sources_for(retriever, {"where": "Kenya"})          # USA only
    assert {"Kenya STEM Fellowship", "Code Cup", "Junior Med Camp"} >= sources_for(retriever, {"where": "Kenya"})
    assert sources_for(retriever, {"grade": 8}) == {"Med Camp", "Junior Med Camp", "Kenya STEM Fellowship"}


def test_ask_filter_with_no_matches(retriever):
    llm = FakeStreamingLLM()
    r = client_for(retriever, llm).post("/ask", json={"question": "anything", "filters": {"type": "Internship"}})
    events = parse_sse(r.text)
    assert events[0][1]["sources"] == []
    assert "".join(d["text"] for e, d in events if e == "token") == generation.NO_SOURCES_MESSAGE
    assert llm.calls == []  # Claude not called without sources


def test_ask_refusal_replaces_text(retriever):
    llm = FakeStreamingLLM(text="partial", stop_reason="refusal")
    events = parse_sse(client_for(retriever, llm).post("/ask", json={"question": "medicine"}).text)
    assert ("replace", {"text": generation.REFUSAL_MESSAGE}) in events
    assert events[-1][1]["refused"] is True


def test_ask_error_event_is_generic(retriever):
    events = parse_sse(client_for(retriever, FakeStreamingLLM(fail=True))
                       .post("/ask", json={"question": "medicine"}).text)
    assert events[-1][0] == "error"
    assert "question" not in events[-1][1]["message"] and "exploded" not in events[-1][1]["message"]


@pytest.mark.parametrize("payload", [
    {"question": ""},
    {"question": "x" * 1001},
    {"question": "hi", "filters": {"age": 40}},
    {"question": "hi", "filters": {"grade": 13}},
    {"question": "hi", "email": "kid@example.com"},          # unknown fields rejected
    {"question": "hi", "filters": {"name": "Amina"}},
    {},
])
def test_ask_validation(retriever, payload):
    assert client_for(retriever).post("/ask", json=payload).status_code == 422


def test_ask_unavailable_without_llm(retriever):
    c = TestClient(create_app(AppState(retriever=retriever, llm=None, errors={"llm": "x"})))
    assert c.post("/ask", json={"question": "hi"}).status_code == 503


# ---- privacy ---------------------------------------------------------------------------

def test_logs_never_contain_identifying_details(retriever, caplog):
    secret_q = "Hi I'm Amina Okafor, amina.okafor@example.com, I'm 15 and live at 12 Baker Street. Medicine camps?"
    c = client_for(retriever)
    with caplog.at_level(logging.DEBUG):
        c.post("/ask", json={"question": secret_q, "filters": {"age": 15, "where": "Kenya"}})
        c.post("/ask", json={"question": secret_q + " again"}, headers={"X-Forwarded-For": "203.0.113.9"})
        c.post("/ask", json={"question": secret_q, "email": "amina.okafor@example.com"})  # 422
        c.get("/opportunities/Amina%20Okafor")
        client_for(retriever, FakeStreamingLLM(fail=True)).post("/ask", json={"question": secret_q})
    text = "\n".join(r.getMessage() for r in caplog.records)
    for needle in ("Amina", "Okafor", "example.com", "Baker", "Medicine camps", "Kenya", "203.0.113.9", "testclient"):
        assert needle not in text, needle
    asks = [json.loads(r.getMessage()) for r in caplog.records
            if r.name == "scholarrag.requests" and '"event": "ask"' in r.getMessage()]
    assert asks and set(asks[0]) <= {"event", "request_id", "route", "status", "mode", "chunk_ids",
                                     "n_sources", "filters_used", "stop_reason", "refused",
                                     "n_tokens_out", "retrieval_ms", "ttft_ms", "total_ms", "embed_ms",
                                     "faiss_ms", "bm25_ms", "rerank_ms", "ts"}
    assert asks[0]["filters_used"] == ["where", "age"] and len(asks[0]["request_id"]) == 32
    assert all(":" in cid for cid in asks[0]["chunk_ids"])
    # the 404 for a name-like path is logged by route template, not the raw path
    http = [json.loads(r.getMessage()) for r in caplog.records if '"event": "http"' in r.getMessage()]
    assert {"route": "/opportunities/{name:path}", "status": 404} in [
        {k: h[k] for k in ("route", "status")} for h in http]


def test_log_event_drops_unknown_fields(caplog):
    with caplog.at_level(logging.INFO, logger="scholarrag.requests"):
        rec = log_event(event="x", question="my name is Amina", age=15)
    assert "question" not in rec and "age" not in rec
    assert rec["dropped_fields"] == ["age", "question"]
    assert "Amina" not in caplog.text
