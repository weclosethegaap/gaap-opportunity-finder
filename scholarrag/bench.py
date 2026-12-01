"""Latency benchmark: send N questions and report p50/p95 for total time and time to first token.

  # against a running server (real end-to-end: network + retrieval + Claude streaming)
  python -m scholarrag.bench run --url http://localhost:8000 --label server

  # in-process, through the same /ask streaming code path
  python -m scholarrag.bench run --label after                 # real Claude if configured
  python -m scholarrag.bench run --label before --no-cache     # caches off
  python -m scholarrag.bench run --stub-llm --rerank-depth 10  # isolate retrieval + server overhead

  python -m scholarrag.bench report bench/results/*.json       # one comparison table

TTFT here is time to the first *text* token the student sees (Claude may think before that).
With --stub-llm the LLM answers instantly, so TTFT ~= retrieval + server overhead; such rows are
marked "stub" and are not end-to-end numbers.

Questions come from eval/questions.jsonl if it exists, else eval/bench_questions.txt. Each run
does `--passes` passes over the same questions: pass 1 starts with empty caches (every query is
new), later passes repeat them (what caching buys for repeated questions).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from scholarrag.config import ROOT, RetrievalConfig

BENCH_DIR = ROOT / "bench"
RESULTS_DIR = BENCH_DIR / "results"
WARMUP = ["warm up query about scholarships", "summer program warmup", "coding contest warm-up"]


def load_questions(n: int, path: Path | None = None) -> list[str]:
    candidates = [path] if path else [ROOT / "eval" / "questions.jsonl", ROOT / "eval" / "bench_questions.txt"]
    for p in candidates:
        if p and p.exists():
            if p.suffix == ".jsonl":
                qs = [json.loads(line)["question"] for line in p.open(encoding="utf-8") if line.strip()]
            else:
                qs = [ln.strip() for ln in p.open(encoding="utf-8") if ln.strip() and not ln.startswith("#")]
            qs = list(dict.fromkeys(qs))  # distinct, keep order
            if len(qs) < n:
                print(f"note: only {len(qs)} distinct questions in {p}", file=sys.stderr)
            return qs[:n]
    raise FileNotFoundError("No questions file found")


def pct(xs: list[float], q: float) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(float(np.percentile(xs, q)), 1) if xs else None


def summarize(records: list[dict]) -> dict:
    def col(k):
        return [r.get(k) for r in records]
    out = {"n": len(records), "errors": sum(bool(r.get("error")) for r in records)}
    for k in ("total_ms", "ttft_ms", "retrieval_ms", "rerank_ms", "embed_ms", "bm25_ms", "faiss_ms"):
        out[f"{k}_p50"], out[f"{k}_p95"] = pct(col(k), 50), pct(col(k), 95)
    return out


# ---- in-process --------------------------------------------------------------------------

class StubLLM:
    """Answers instantly: isolates retrieval + server overhead. Never used for end-to-end numbers."""

    def __init__(self):
        from scholarrag.llm import LLMSettings
        self.settings = LLMSettings(model="stub")

    def stream_text(self, system, user, max_tokens=None, cache_system=False) -> Iterator:
        from scholarrag.llm import LLMResult
        text = "Here are some options. Please confirm deadlines on the official sites."
        for i in range(0, len(text), 16):
            yield text[i:i + 16]
        yield LLMResult(text, "end_turn", "stub")


def parse_sse_block(block: str) -> tuple[str, dict]:
    lines = dict(line.split(": ", 1) for line in block.strip().splitlines() if ": " in line)
    return lines.get("event", ""), json.loads(lines.get("data", "{}"))


def time_stream(chunks: Iterator[str]) -> dict:
    """Consume an SSE stream (iterator of 'event: ...\\ndata: ...\\n\\n' strings)."""
    t0 = time.perf_counter()
    rec: dict = {}
    buf = ""
    for piece in chunks:
        buf += piece
        while "\n\n" in buf:
            block, buf = buf.split("\n\n", 1)
            event, data = parse_sse_block(block)
            if event == "token" and "ttft_ms" not in rec:
                rec["ttft_ms"] = (time.perf_counter() - t0) * 1000
            elif event == "done":
                server = data.get("timings", {})
                for k in ("retrieval_ms", "rerank_ms", "embed_ms", "bm25_ms", "faiss_ms"):
                    if k in server:
                        rec[k] = server[k]
                rec["stop_reason"] = data.get("stop_reason")
            elif event == "error":
                rec["error"] = data.get("message", "error")
    rec["total_ms"] = (time.perf_counter() - t0) * 1000
    return rec


def run_in_process(questions: list[str], cfg: RetrievalConfig, stub: bool, passes: int) -> tuple[list[dict], dict]:
    from scholarrag.api.app import AppState, AskRequest, stream_ask
    from scholarrag.llm import ClaudeLLM, LLMSettings
    from scholarrag.retrieval.retriever import Retriever

    t0 = time.perf_counter()
    retriever = Retriever.from_config(cfg)
    load_s = time.perf_counter() - t0
    llm = StubLLM() if stub else ClaudeLLM(LLMSettings.from_env("answer"))
    state = AppState(retriever=retriever, llm=llm)
    for q in WARMUP:  # models are warmed at server startup too
        list(stream_ask(state, AskRequest(question=q), "warmup"))
    if hasattr(retriever.embedder, "clear"):
        retriever.embedder.clear()
    if hasattr(retriever.reranker, "clear"):
        retriever.reranker.clear()

    records = []
    for p in range(1, passes + 1):
        for i, q in enumerate(questions):
            rec = time_stream(stream_ask(state, AskRequest(question=q), f"bench-{p}-{i}"))
            rec |= {"pass": p, "i": i}
            records.append(rec)
    info = {"model_load_s": round(load_s, 2), "llm": "stub" if stub else llm.settings.model,
            "llm_effort": None if stub else llm.settings.effort,
            "device": str(getattr(getattr(retriever.reranker, "_model", None), "device", None)
                          or getattr(getattr(getattr(retriever.reranker, "inner", None), "_model", None), "device", "")),
            "cache_stats": {k: v.stats() for k, v in (("query_embeddings", retriever.embedder),
                                                     ("rerank_pairs", retriever.reranker))
                            if hasattr(v, "stats")}}
    return records, info


# ---- over HTTP ---------------------------------------------------------------------------

def run_http(questions: list[str], url: str, passes: int, timeout: float) -> tuple[list[dict], dict]:
    import httpx

    records = []
    with httpx.Client(timeout=timeout) as client:
        health = client.get(f"{url}/health").json()
        for p in range(1, passes + 1):
            for i, q in enumerate(questions):
                try:
                    with client.stream("POST", f"{url}/ask", json={"question": q}) as resp:
                        if resp.status_code != 200:
                            rec = {"error": f"http_{resp.status_code}", "total_ms": None}
                        else:
                            rec = time_stream(resp.iter_text())
                except httpx.HTTPError as e:
                    rec = {"error": type(e).__name__, "total_ms": None}
                rec |= {"pass": p, "i": i}
                records.append(rec)
    return records, {"llm": health.get("model"), "mode": health.get("mode"), "server": url}


# ---- CLI -----------------------------------------------------------------------------------

def cmd_run(args) -> int:
    questions = load_questions(args.n, args.questions)
    if args.url:
        records, info = run_http(questions, args.url.rstrip("/"), args.passes, args.timeout)
        config = {"via": "http"}
    else:
        cfg = RetrievalConfig()
        changes = {}
        if args.rerank_depth:
            changes["rerank_depth"] = args.rerank_depth
        if args.no_cache:
            changes |= {"query_cache_size": 0, "rerank_cache_size": 0}
        if args.device:
            changes["device"] = args.device
        cfg = dataclasses.replace(cfg, **changes)
        if not args.stub_llm and not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("CLAUDE_MODEL")):
            print("ANTHROPIC_API_KEY / CLAUDE_MODEL not set: use --stub-llm for a retrieval-only run.", file=sys.stderr)
            return 2
        records, info = run_in_process(questions, cfg, args.stub_llm, args.passes)
        config = {"via": "in-process", "mode": cfg.mode, "rerank_depth": cfg.rerank_depth,
                  "query_cache_size": cfg.query_cache_size, "rerank_cache_size": cfg.rerank_cache_size,
                  "device": info.get("device")}
    by_pass = {p: summarize([r for r in records if r["pass"] == p]) for p in range(1, args.passes + 1)}
    out = {
        "label": args.label, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config, "info": info, "n_questions": len(questions),
        "machine": f"{platform.system()} {platform.machine()} py{platform.python_version()}",
        "summary": by_pass, "records": records,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.label}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(render_table([out]))
    print(f"\nSaved {path}")
    return 0


def _f(x) -> str:
    return "–" if x is None else (f"{x:,.0f}" if x >= 100 else f"{x:.1f}")


def render_table(results: list[dict]) -> str:
    lines = [
        "| Config | LLM | Pass | n | Total p50 | Total p95 | TTFT p50 | TTFT p95 | Retrieval p50 | Retrieval p95 | Rerank p50 | Embed p50 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        for p, s in r["summary"].items():
            pass_name = "cold" if str(p) == "1" else "repeat"
            lines.append(
                f"| {r['label']} | {r['info'].get('llm')} | {pass_name} | {s['n']} | {_f(s['total_ms_p50'])} | "
                f"{_f(s['total_ms_p95'])} | {_f(s['ttft_ms_p50'])} | {_f(s['ttft_ms_p95'])} | "
                f"{_f(s['retrieval_ms_p50'])} | {_f(s['retrieval_ms_p95'])} | {_f(s['rerank_ms_p50'])} | "
                f"{_f(s['embed_ms_p50'])} |")
    return "\n".join(lines)


def cmd_report(args) -> int:
    results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.files]
    print("All times in milliseconds.\n")
    print(render_table(results))
    return 0


def main(argv: list[str] | None = None) -> int:
    from scholarrag.logging_utils import setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", default="run")
    r.add_argument("-n", type=int, default=100)
    r.add_argument("--questions", type=Path)
    r.add_argument("--passes", type=int, default=2)
    r.add_argument("--url", help="benchmark a running server instead of in-process")
    r.add_argument("--timeout", type=float, default=120)
    r.add_argument("--stub-llm", action="store_true", help="instant fake LLM (retrieval + overhead only)")
    r.add_argument("--no-cache", action="store_true", help="disable query-embedding and rerank caches")
    r.add_argument("--rerank-depth", type=int)
    r.add_argument("--device", choices=["cpu", "mps", "cuda"])
    rp = sub.add_parser("report")
    rp.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    setup_logging(False)
    import logging
    logging.getLogger("scholarrag.requests").setLevel(logging.WARNING)  # one JSON line per request is noise here
    return cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
