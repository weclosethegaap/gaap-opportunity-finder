"""Run the eval for each retrieval config and write raw JSON + a markdown report.

  python -m scholarrag.eval.run --retrieval-only            # recall@5 / MRR, free
  python -m scholarrag.eval.run --yes                       # + generation, faithfulness, citations
  python -m scholarrag.eval.run --modes hybrid,hybrid_rerank --limit 20 --yes

Output (one run = one directory, everything needed to recompute the numbers):
  eval/reports/<run_id>/run.json             config, models, prompt versions, file hashes, git commit
  eval/reports/<run_id>/results_<mode>.json  per-question records: retrieved chunk ids/opportunities,
                                             answer, judge claims with reasons, per-question metrics
  eval/reports/<run_id>.md                   the comparison report (regenerate: python -m scholarrag.eval.report <dir>)

Until every question has needs_review: false, reports are stamped DRAFT and --final is refused.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from scholarrag.config import RETRIEVAL_MODES, ROOT, IngestConfig, RetrievalConfig
from scholarrag.eval import judge as judge_mod
from scholarrag.eval.metrics import citation_url_validity, faithfulness_from_judgement, retrieval_metrics
from scholarrag.eval.questions import Question, file_sha256, load_questions
from scholarrag.eval.report import write_report
from scholarrag import generation
from scholarrag.llm import ClaudeLLM, LLMSettings, ResponseCache
from scholarrag.logging_utils import setup_logging
from scholarrag.retrieval.retriever import Retriever, SearchResult

log = logging.getLogger("scholarrag.eval")

REPORTS_DIR = ROOT / "eval" / "reports"
CACHE_DIR = ROOT / "eval" / "cache"
QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
DEEP_K = 50   # retrieve this many chunks for MRR / distinct-opportunity recall
CONTEXT_K = 5  # chunks passed to the generator (and used for recall@5)


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "") if out.returncode == 0 else None
    except Exception:
        return None


def retrieve_record(retriever: Retriever, q: Question, mode: str) -> tuple[dict, list[SearchResult]]:
    t0 = time.perf_counter()
    deep = retriever.search(q.question, k=DEEP_K, mode=mode)
    ms = (time.perf_counter() - t0) * 1000
    context = deep[:CONTEXT_K]
    rec = {
        "id": q.id, "question": q.question, "category": q.category, "aspect": q.aspect,
        "gold": q.gold_opportunities, "needs_review": q.needs_review,
        "retrieval_ms": round(ms, 1),
        "retrieved": [{"chunk_id": r.chunk.chunk_id, "opportunity": r.opportunity,
                       "source_url": r.source_url, "score": r.score, "ranks": r.ranks} for r in deep],
        "metrics": retrieval_metrics([r.opportunity for r in deep], q.gold_opportunities, CONTEXT_K),
    }
    return rec, context


def answer_and_judge(rec: dict, q: Question, context: list[SearchResult],
                     answer_llm: ClaudeLLM, judge_llm: ClaudeLLM) -> dict:
    t0 = time.perf_counter()
    ans = generation.generate_answer(answer_llm, q.question, context)
    rec["generation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    rec["answer"] = ans.text
    rec["answer_refused"] = ans.refused
    rec["answer_stop_reason"] = ans.stop_reason
    rec["answer_usage"] = ans.usage
    allowed = [u for r in context for u in (r.chunk.metadata.get("source_url"),
                                            r.chunk.metadata.get("official_link"),
                                            r.chunk.metadata.get("requested_url"))]
    rec["metrics"].update(citation_url_validity(ans.text, allowed))
    if ans.refused:
        rec["judgement"] = {"claims": [], "abstained": False, "skipped": "answer refused"}
    else:
        rec["judgement"] = judge_mod.judge_answer(judge_llm, q.question, ans.text, context)
    rec["metrics"].update(faithfulness_from_judgement(rec["judgement"]))
    return rec


def run_mode(retriever: Retriever, questions: list[Question], mode: str,
             answer_llm: ClaudeLLM | None, judge_llm: ClaudeLLM | None, concurrency: int) -> list[dict]:
    # Retrieval in the main thread (models aren't guaranteed thread-safe), LLM calls in parallel.
    pairs = [retrieve_record(retriever, q, mode) for q in questions]
    if answer_llm is None:
        return [rec for rec, _ in pairs]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(answer_and_judge, rec, q, ctx, answer_llm, judge_llm)
                   for (rec, ctx), q in zip(pairs, questions)]
        results = []
        for i, f in enumerate(futures, 1):
            try:
                results.append(f.result())
            except Exception as e:  # keep going; record the failure
                rec = pairs[i - 1][0]
                rec["error"] = f"{type(e).__name__}: {e}"
                log.error("%s failed: %s", rec["id"], rec["error"])
                results.append(rec)
            if i % 10 == 0:
                log.info("  %s: %d/%d answered and judged", mode, i, len(futures))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    ap.add_argument("--modes", default=",".join(RETRIEVAL_MODES))
    ap.add_argument("--retrieval-only", action="store_true", help="skip generation and judging (no API calls)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rerank-depth", type=int, help="override rerank depth (Phase 5 sweeps)")
    ap.add_argument("--final", action="store_true", help="only allowed once every label is reviewed")
    ap.add_argument("--yes", action="store_true", help="confirm Claude API calls (they cost money)")
    ap.add_argument("--run-id")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    setup_logging(args.verbose)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in RETRIEVAL_MODES]
    if bad:
        print(f"Unknown mode(s) {bad}; choose from {RETRIEVAL_MODES}", file=sys.stderr)
        return 2

    cfg = RetrievalConfig()
    if args.rerank_depth:
        cfg = dataclasses.replace(cfg, rerank_depth=args.rerank_depth)
    retriever = Retriever.from_config(cfg, tuple(modes))
    retriever.store.check_fresh(IngestConfig().corpus_path)
    known = {c.metadata["opportunity"] for c in retriever.store.chunks}
    questions = load_questions(args.questions, known)
    if args.limit:
        questions = questions[:args.limit]
    unreviewed = sum(q.needs_review for q in questions)
    if args.final and unreviewed:
        print(f"--final refused: {unreviewed} question(s) still have needs_review: true.", file=sys.stderr)
        return 2

    answer_llm = judge_llm = None
    if not args.retrieval_only:
        calls = 2 * len(questions) * len(modes)
        print(f"This run makes ~{calls} Claude calls ({len(questions)} questions x {len(modes)} modes "
              f"x answer+judge). Cached calls are free on reruns.")
        if not args.yes:
            print("Re-run with --yes to proceed, or use --retrieval-only.")
            return 1
        answer_llm = ClaudeLLM(LLMSettings.from_env("answer"), cache=ResponseCache(CACHE_DIR / "answers"))
        judge_llm = ClaudeLLM(LLMSettings.from_env("judge"), cache=ResponseCache(CACHE_DIR / "judge"))

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = REPORTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "questions_file": str(args.questions.relative_to(ROOT) if args.questions.is_relative_to(ROOT) else args.questions),
        "questions_sha256": file_sha256(args.questions),
        "n_questions": len(questions),
        "n_unreviewed": unreviewed,
        "final": bool(args.final),
        "retrieval_only": args.retrieval_only,
        "modes": modes,
        "retrieval_config": {k: str(v) for k, v in dataclasses.asdict(cfg).items()},
        "deep_k": DEEP_K, "context_k": CONTEXT_K,
        "index_meta": retriever.store.meta,
        "answer_model": answer_llm.settings.model if answer_llm else None,
        "judge_model": judge_llm.settings.model if judge_llm else None,
        "answer_effort": answer_llm.settings.effort if answer_llm else None,
        "judge_effort": judge_llm.settings.effort if judge_llm else None,
        "prompt_version": generation.PROMPT_VERSION,
        "judge_version": judge_mod.JUDGE_VERSION,
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=2, default=str), encoding="utf-8")

    for mode in modes:
        log.info("Mode %s: %d questions", mode, len(questions))
        results = run_mode(retriever, questions, mode, answer_llm, judge_llm, args.concurrency)
        (out_dir / f"results_{mode}.json").write_text(
            json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    report_path = write_report(out_dir)
    print(f"\nRaw results: {out_dir}\nReport: {report_path}")
    print(report_path.read_text(encoding="utf-8").split("## Details")[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
