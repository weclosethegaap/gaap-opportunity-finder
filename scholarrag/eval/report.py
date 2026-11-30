"""Markdown report from a run directory's raw JSON (so reports can always be regenerated).

  python -m scholarrag.eval.report eval/reports/<run_id>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scholarrag.config import RETRIEVAL_MODES
from scholarrag.eval.metrics import mean_ci

K = 5


def _fmt(ci: dict, pct: bool = True, show_ci: bool = True) -> str:
    if ci["mean"] is None:
        return "–"
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}")
    s = f(ci["mean"])
    return f"{s} [{f(ci['lo'])}–{f(ci['hi'])}]" if show_ci and ci["n"] > 1 else s


def summarize(records: list[dict]) -> dict:
    m = [r["metrics"] for r in records]
    answerable = [x for x, r in zip(m, records) if r["gold"]]
    unans = [x for x, r in zip(m, records) if not r["gold"]]
    judged = [x for x in m if "faithfulness" in x]
    return {
        "n": len(records),
        "n_answerable": len(answerable),
        "recall": mean_ci([x[f"recall@{K}"] for x in answerable]),
        "recall_distinct": mean_ci([x[f"recall@{K}_distinct"] for x in answerable]),
        "mrr": mean_ci([x["mrr"] for x in answerable]),
        "distinct_top5": mean_ci([x[f"distinct_in_top{K}"] for x in m]),
        "faithfulness": mean_ci([x.get("faithfulness") for x in judged]),
        "citation_accuracy": mean_ci([x.get("citation_accuracy") for x in judged]),
        "url_validity": mean_ci([x.get("url_validity") for x in judged]),
        "abstain_unanswerable": mean_ci([float(x["abstained"]) for x in unans if "abstained" in x]),
        "false_abstain": mean_ci([float(x["abstained"]) for x, r in zip(m, records)
                                  if r["gold"] and "abstained" in x]),
        "n_judged": len(judged),
        "n_errors": sum("error" in r for r in records),
        "retrieval_ms_p50": sorted(r["retrieval_ms"] for r in records)[len(records) // 2] if records else None,
    }


def by_category(records: list[dict]) -> dict[str, dict]:
    cats: dict[str, list[dict]] = {}
    for r in records:
        cats.setdefault(r["category"], []).append(r)
    return {c: summarize(rs) for c, rs in sorted(cats.items())}


def render(run: dict, results: dict[str, list[dict]]) -> str:
    draft = run["n_unreviewed"] > 0 or not run.get("final")
    lines = [f"# ScholarRAG eval: {run['run_id']}", ""]
    if draft:
        lines += [f"> **DRAFT. Not final metrics.** {run['n_unreviewed']} of {run['n_questions']} "
                  f"questions still have `needs_review: true`, so their labels haven't been "
                  f"checked by a person yet.", ""]
    lines += [
        f"- Questions: `{run['questions_file']}` ({run['n_questions']} items, sha256 `{run['questions_sha256'][:12]}`)",
        f"- Index: {run['index_meta'].get('n_chunks')} chunks from {run['index_meta'].get('n_opportunities')} "
        f"opportunities, corpus sha256 `{str(run['index_meta'].get('corpus_sha256'))[:12]}`",
        f"- Models: embed `{run['index_meta'].get('embed_model')}`, rerank "
        f"`{run['retrieval_config'].get('rerank_model')}` (depth {run['retrieval_config'].get('rerank_depth')}), "
        + (f"answer `{run.get('answer_model')}`, judge `{run.get('judge_model')}`"
           if run.get("answer_model") else "no generation (retrieval-only run)"),
        f"- Prompt {run.get('prompt_version')}, judge rubric {run.get('judge_version')}, commit `{run.get('git_commit')}`",
        "",
        "## Retrieval and answer quality by config",
        "",
        "Values are % (MRR as a 0–1 score) with 95% bootstrap intervals.",
        "",
        f"| Config | Recall@{K} | Recall@{K} (distinct opps) | MRR | Distinct opps in top {K} | "
        f"Faithfulness | Citation accuracy | Valid links | Abstains when uncovered | n |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    summaries = {}
    for mode in [m for m in RETRIEVAL_MODES if m in results]:
        s = summaries[mode] = summarize(results[mode])
        lines.append(
            f"| {mode} | {_fmt(s['recall'])} | {_fmt(s['recall_distinct'])} | {_fmt(s['mrr'], pct=False)} | "
            f"{_fmt(s['distinct_top5'], pct=False, show_ci=False)} | {_fmt(s['faithfulness'])} | "
            f"{_fmt(s['citation_accuracy'])} | {_fmt(s['url_validity'])} | "
            f"{_fmt(s['abstain_unanswerable'])} | {s['n']} |")
    lines += [
        "",
        f"- **Recall@{K}**: share of gold opportunities that appear in the {K} chunks given to the "
        f"model. **Distinct**: the same, but over the first {K} *different* opportunities in the "
        f"top {run.get('deep_k')} chunks. **MRR**: reciprocal rank of the first gold opportunity. "
        f"Recall and MRR only count questions that have gold opportunities.",
        "- **Faithfulness** (strict): fully supported claims divided by all claims, as judged against "
        "the retrieved chunks. **Citation accuracy**: of the claims tied to a link, how many does the "
        "linked source actually support. **Valid links**: share of URLs in answers that come from the "
        "retrieved sources (checked by code, not the judge).",
        "",
        "## By question category",
        "",
        f"| Config | Category | n | Recall@{K} | Recall@{K} distinct | MRR | Faithfulness |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in summaries:
        for cat, s in by_category(results[mode]).items():
            lines.append(f"| {mode} | {cat} | {s['n']} | {_fmt(s['recall'], show_ci=False)} | "
                         f"{_fmt(s['recall_distinct'], show_ci=False)} | {_fmt(s['mrr'], pct=False, show_ci=False)} | "
                         f"{_fmt(s['faithfulness'], show_ci=False)} |")
    lines += ["", "## Details", ""]
    for mode, s in summaries.items():
        lines.append(f"- {mode}: {s['n_judged']} judged, {s['n_errors']} errors, "
                     f"false abstentions on answerable questions {_fmt(s['false_abstain'], show_ci=False)}, "
                     f"retrieval p50 {s['retrieval_ms_p50']} ms")
    # Lowest-recall questions for the best mode, to guide label review / tuning
    if summaries:
        best = max(summaries, key=lambda m: summaries[m]["recall"]["mean"] or 0)
        misses = [r for r in results[best] if r["gold"] and (r["metrics"][f"recall@{K}"] or 0) < 1][:15]
        if misses:
            lines += ["", f"### Missed gold in {best} (first 15)", "",
                      "| id | question | gold | top-5 opportunities |", "|---|---|---|---|"]
            for r in misses:
                top = list(dict.fromkeys(x["opportunity"] for x in r["retrieved"][:K]))
                lines.append(f"| {r['id']} | {r['question'][:70]} | {'; '.join(r['gold'])[:80]} | {'; '.join(top)[:90]} |")
    lines.append("")
    return "\n".join(lines)


def write_report(run_dir: Path) -> Path:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    results = {}
    for mode in run["modes"]:
        p = run_dir / f"results_{mode}.json"
        if p.exists():
            results[mode] = json.loads(p.read_text(encoding="utf-8"))
    out = run_dir.parent / f"{run_dir.name}.md"
    out.write_text(render(run, results), encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    print(write_report(Path(sys.argv[1])))
