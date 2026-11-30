"""Score a run folder: correctness, citations, refusals, retrieval, cost, latency.

Usage:
    uv run python -m fbqa.evals.score runs/<dir>
    uv run python -m fbqa.evals.score runs/<dir> --no-judge     # free metrics only

Rules that keep the numbers honest:
- Single-number answers are scored by code (±1%). Sentence answers are scored by the judge.
- The judge also grades the numeric answers. Agreement with the code score is a free
  check on the judge.
- An API error or a judge failure is NaN (missing), never 0. The error count is reported.
- Judge verdicts are cached in judgments.jsonl, so re-scoring costs nothing.
"""

import argparse
import json
import math
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fbqa.data import load_questions
from fbqa.evals.judge import judge
from fbqa.evals.numeric import numeric_match, parse_reference_number
from fbqa.evals.stats import bootstrap_ci, percentile

NAN = float("nan")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def citation_scores(cited: set, evidence: set) -> tuple[float, float]:
    """precision = share of cited pages that are evidence pages (NaN if nothing cited).
    recall = share of evidence pages that were cited."""
    precision = len(cited & evidence) / len(cited) if cited else NAN
    recall = len(cited & evidence) / len(evidence) if evidence else NAN
    return precision, recall


def _run_judges(run_dir: Path, items: list[tuple[dict, object]], workers: int) -> dict:
    path = run_dir / "judgments.jsonl"
    cache = {f'{j["run"]}:{j["id"]}': j for j in _read_jsonl(path)}
    todo = [(a, q) for a, q in items if f'{a["run"]}:{a["id"]}' not in cache]
    if not todo:
        return cache
    lock = threading.Lock()

    def work(item):
        a, q = item
        try:
            res = judge(q.question, q.answer, a["answer"], a.get("reasoning", ""))
            usage = res.to_dict()
            data = usage.pop("data")
            return {"id": a["id"], "run": a["run"], "ok": True, "verdict": data["verdict"],
                    "reasoning": data["reasoning"], "usage": usage}
        except Exception as e:
            return {"id": a["id"], "run": a["run"], "ok": False, "error": f"{type(e).__name__}: {e}"}

    print(f"Judging {len(todo)} answers ...")
    with ThreadPoolExecutor(workers) as pool, open(path, "a") as f:
        for rec in pool.map(work, todo):
            with lock:
                f.write(json.dumps(rec) + "\n")
            cache[f'{rec["run"]}:{rec["id"]}'] = rec
    return cache


def score_run(run_dir: Path, use_judge: bool = True, workers: int = 4) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    qs = {q.id: q for q in load_questions()}
    ret_rows = _read_jsonl(run_dir / "retrieval.jsonl")
    retrieval = {r["id"]: r["hits"] for r in ret_rows}
    routes = {r["id"]: r["route"] for r in ret_rows if "route" in r}
    answers = [a for p in sorted(run_dir.glob("answers_r*.jsonl")) for a in _read_jsonl(p)]
    ok_answers = [a for a in answers if a["ok"]]

    judgments = _run_judges(run_dir, [(a, qs[a["id"]]) for a in ok_answers], workers) if use_judge else {}

    rows = []
    for a in answers:
        q = qs[a["id"]]
        evidence = q.evidence_pages
        hits = retrieval.get(a["id"], [])
        if "seen_pages" in a:  # agent: "retrieved" = every page a tool showed it
            hits = [{"doc_name": d, "page": p} for d, p in a["seen_pages"]]
        row = {
            "id": q.id, "run": a["run"], "question_type": q.question_type, "ok": a["ok"],
            "retrieval_page_hit": float(any((h["doc_name"], h["page"]) in evidence for h in hits)),
            "retrieval_doc_hit": float(any(h["doc_name"] == q.doc_name for h in hits)),
        }
        rt = routes.get(a["id"])
        if rt is not None:
            # Router accuracy: did it pick the filing FinanceBench labels as the source?
            row["route_hit"] = float(q.doc_name in rt["doc_names"])
            row["route_n_docs"] = len(rt["doc_names"])
            row["route_failed"] = "error" in rt
            ru = rt.get("usage") or {}
            row["route_cost"] = ru.get("cost_usd", 0.0) if a["run"] == 0 else 0.0  # routed once, shared by runs
            row["route_latency"] = ru.get("latency_s")
        if not a["ok"]:
            row.update(correct=NAN, method="error")
            rows.append(row)
            continue

        num = numeric_match(q.answer, a["answer"])
        j = judgments.get(f'{a["run"]}:{a["id"]}')
        judge_correct = (j["verdict"] == "correct") if j and j["ok"] else None
        if num is not None:
            correct, method = float(num), "numeric"
        elif judge_correct is not None:
            correct, method = float(judge_correct), "judge"
        else:
            correct, method = NAN, "unscored"

        cited = {tuple(c) for c in a["citations"]}
        precision, recall = citation_scores(cited, evidence)
        u = a["usage"]
        row.update(
            correct=correct, method=method, numeric=num, judge=judge_correct,
            refused=not a["answerable"],
            cite_precision=precision, cite_recall=recall, n_cited=len(cited),
            invalid_citation=bool(a["invalid_citation_ids"]),
            answer_cost=u["cost_usd"], answer_latency=u["latency_s"],
            input_tokens=u["input_tokens"], output_tokens=u["output_tokens"],
            judge_cost=(j["usage"]["cost_usd"] if j and j["ok"] else 0.0),
        )
        if "trace" in a:
            row.update(agent_steps=u.get("steps"), agent_tool_calls=u.get("tool_calls"),
                       agent_llm_calls=u.get("llm_calls"), agent_forced=a.get("stop") == "forced",
                       agent_no_answer=a.get("stop") == "no_answer",
                       agent_pages_seen=len(a.get("seen_pages", [])), agent_pages_opened=len(a.get("opened_pages", [])),
                       agent_evidence_opened=float(any(tuple(p) in evidence for p in a.get("opened_pages", []))))
        rows.append(row)

    (run_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = summarize(rows, cfg, n_judge_errors=sum(1 for j in judgments.values() if not j["ok"]))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    md = to_markdown(summary)
    (run_dir / "summary.md").write_text(md)
    print(md)
    return summary


def _matrix(rows: list[dict], key: str, n_runs: int, ids: list[str]) -> np.ndarray:
    """runs x questions matrix of a metric, NaN where missing."""
    col = {qid: i for i, qid in enumerate(ids)}
    m = np.full((n_runs, len(ids)), NAN)
    for r in rows:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            m[r["run"], col[r["id"]]] = float(v)
    return m


def summarize(rows: list[dict], cfg: dict, n_judge_errors: int = 0) -> dict:
    ids = sorted({r["id"] for r in rows})
    n_runs = max(r["run"] for r in rows) + 1
    ok = [r for r in rows if r["ok"]]

    def ci(key, subset=None):
        sub = rows if subset is None else subset
        mean, lo, hi = bootstrap_ci(_matrix(sub, key, n_runs, ids))
        return {"mean": mean, "lo": lo, "hi": hi}

    by_type = {}
    for t in sorted({r["question_type"] for r in rows}):
        by_type[t] = ci("correct", [r for r in rows if r["question_type"] == t])

    hit = [r for r in ok if r["retrieval_page_hit"] == 1.0]
    miss = [r for r in ok if r["retrieval_page_hit"] == 0.0]
    both = [r for r in ok if r.get("numeric") is not None and r.get("judge") is not None]

    def mean(vals):
        v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
        return float(np.mean(v)) if v else NAN

    n_q = len(ids)
    answer_cost = sum(r.get("answer_cost", 0) or 0 for r in ok)
    route_rows = [r for r in rows if "route_hit" in r and r["run"] == 0]
    route_cost = sum(r.get("route_cost", 0) or 0 for r in route_rows)
    judge_cost = sum(r.get("judge_cost", 0) or 0 for r in ok)
    return {
        "name": cfg["name"], "model": cfg["model"], "effort": cfg["effort"], "k": cfg["k"],
        "expand": cfg.get("expand", "none"),
        "n_questions": n_q, "n_runs": n_runs,
        "n_errors": sum(1 for r in rows if not r["ok"]), "n_judge_errors": n_judge_errors,
        "n_unscored": sum(1 for r in ok if r["method"] == "unscored"),
        "accuracy": ci("correct"),
        "accuracy_by_type": by_type,
        "accuracy_numeric_scored": mean(r["correct"] for r in ok if r["method"] == "numeric"),
        "accuracy_judge_scored": mean(r["correct"] for r in ok if r["method"] == "judge"),
        "n_numeric_scored": sum(1 for r in ok if r["method"] == "numeric"),
        "accuracy_when_evidence_retrieved": mean(r["correct"] for r in hit),
        "accuracy_when_evidence_missed": mean(r["correct"] for r in miss),
        "false_refusal_rate": mean(float(r["refused"]) for r in ok),
        "citation_precision": ci("cite_precision", ok),
        "citation_recall": mean(r["cite_recall"] for r in ok),
        "no_citation_rate": mean(float(r["n_cited"] == 0) for r in ok),
        "invalid_citation_rate": mean(float(r["invalid_citation"]) for r in ok),
        "retrieval_page_hit": mean(r["retrieval_page_hit"] for r in rows if r["run"] == 0),
        "retrieval_doc_hit": mean(r["retrieval_doc_hit"] for r in rows if r["run"] == 0),
        "judge_vs_numeric_agreement": mean(float(r["numeric"] == r["judge"]) for r in both),
        "n_judge_vs_numeric": len(both),
        "answer_cost_total": answer_cost,
        "answer_cost_per_question": answer_cost / max(len(ok), 1),
        "judge_cost_total": judge_cost,
        "pipeline": cfg.get("pipeline", "naive"),
        "agent_mean_steps": mean(r.get("agent_steps") for r in ok),
        "agent_mean_tool_calls": mean(r.get("agent_tool_calls") for r in ok),
        "agent_forced_rate": mean(float(r["agent_forced"]) for r in ok if "agent_forced" in r),
        "agent_no_answer": sum(1 for r in ok if r.get("agent_no_answer")),
        "agent_mean_pages_seen": mean(r.get("agent_pages_seen") for r in ok),
        "agent_evidence_opened": mean(r.get("agent_evidence_opened") for r in ok),
        "route": cfg.get("route", "none"),
        "route_accuracy": mean(r["route_hit"] for r in route_rows) if route_rows else None,
        "route_mean_docs": mean(r["route_n_docs"] for r in route_rows) if route_rows else None,
        "route_failures": sum(1 for r in route_rows if r["route_failed"]),
        "route_cost_per_question": route_cost / max(len(route_rows), 1) if route_rows else 0.0,
        "route_latency_p50_s": percentile([r.get("route_latency") for r in route_rows], 50) if route_rows else None,
        "latency_p50_s": percentile([r.get("answer_latency") for r in ok], 50),
        "latency_p95_s": percentile([r.get("answer_latency") for r in ok], 95),
        "mean_input_tokens": mean(r.get("input_tokens") for r in ok),
        "mean_output_tokens": mean(r.get("output_tokens") for r in ok),
    }


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1%}"


def _ci(d) -> str:
    return f'{_pct(d["mean"])} ({_pct(d["lo"])} to {_pct(d["hi"])})'


def to_markdown(s: dict) -> str:
    lines = [
        (f'## {s["name"]}: {s["model"]} agent (effort {s["effort"]})' if s.get("pipeline") == "agent" else
         f'## {s["name"]}: {s["model"]} (effort {s["effort"]}, k={s["k"]}, expand={s.get("expand", "none")}, route={s.get("route", "none")})'),
        "",
        f'{s["n_questions"]} questions x {s["n_runs"]} run(s). Errors: {s["n_errors"]} answer, '
        f'{s["n_judge_errors"]} judge, {s["n_unscored"]} unscored.',
        "",
        "| Metric | Value |",
        "|---|---|",
        f'| **Accuracy** (95% bootstrap CI) | **{_ci(s["accuracy"])}** |',
    ]
    for t, d in s["accuracy_by_type"].items():
        lines.append(f"| - {t} | {_ci(d)} |")
    lines += [
        f'| Accuracy, number answers (code, ±1%, n={s["n_numeric_scored"]}) | {_pct(s["accuracy_numeric_scored"])} |',
        f'| Accuracy, sentence answers (judge) | {_pct(s["accuracy_judge_scored"])} |',
        f'| Accuracy when evidence page was retrieved | {_pct(s["accuracy_when_evidence_retrieved"])} |',
        f'| Accuracy when evidence page was missed | {_pct(s["accuracy_when_evidence_missed"])} |',
        f'| Retrieval: evidence page {"seen by the agent" if s.get("pipeline") == "agent" else "in top-" + str(s["k"])} | {_pct(s["retrieval_page_hit"])} |',
        f'| Retrieval: right document {"seen by the agent" if s.get("pipeline") == "agent" else "in top-" + str(s["k"])} | {_pct(s["retrieval_doc_hit"])} |',
        f'| Citation precision (95% CI) | {_ci(s["citation_precision"])} |',
        f'| Citation recall | {_pct(s["citation_recall"])} |',
        f'| Answers with no citation | {_pct(s["no_citation_rate"])} |',
        f'| Answers citing an invalid excerpt id | {_pct(s["invalid_citation_rate"])} |',
        f'| False refusals (all questions are answerable) | {_pct(s["false_refusal_rate"])} |',
        f'| Judge agrees with ±1% code score (n={s["n_judge_vs_numeric"]}) | {_pct(s["judge_vs_numeric_agreement"])} |',
        f'| Cost per question (answer) | ${s["answer_cost_per_question"]:.4f} |',
    ]
    if s.get("pipeline") == "agent":
        lines += [
            f'| Agent: mean steps / tool calls | {s["agent_mean_steps"]:.1f} / {s["agent_mean_tool_calls"]:.1f} |',
            f'| Agent: budget ran out (forced final answer) | {_pct(s["agent_forced_rate"])} ({s["agent_no_answer"]} with no answer) |',
            f'| Agent: mean pages seen | {s["agent_mean_pages_seen"]:.1f} |',
            f'| Agent: opened an evidence page in full | {_pct(s["agent_evidence_opened"])} |',
        ]
    if s.get("route_accuracy") is not None:
        lines += [
            f'| Router picked the labelled filing | {_pct(s["route_accuracy"])} (mean {s["route_mean_docs"]:.1f} filings, {s["route_failures"]} failures) |',
            f'| Cost per question (router) | ${s["route_cost_per_question"]:.4f} |',
            f'| Router latency p50 | {s["route_latency_p50_s"]:.1f}s |',
        ]
    lines += [
        f'| Total cost (router + answer + judge) | ${s["answer_cost_total"] + s["judge_cost_total"] + s.get("route_cost_per_question", 0) * s["n_questions"]:.2f} |',
        f'| Latency p50 / p95 | {s["latency_p50_s"]:.1f}s / {s["latency_p95_s"]:.1f}s |',
        f'| Mean tokens in / out | {s["mean_input_tokens"]:.0f} / {s["mean_output_tokens"]:.0f} |',
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    score_run(Path(a.run_dir), use_judge=not a.no_judge, workers=a.workers)
