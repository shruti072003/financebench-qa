"""Score a run on the unanswerable set: did the system refuse (or correct a false premise)
instead of inventing an answer?

Usage:
    uv run python -m fbqa.evals.unanswerable runs/<dir>

Two measures:
- abstained: the system set answerable=false. Deterministic, but too strict for false
  premises, where the right reply can be a correction ("AMD's revenue rose 44%").
- handled (LLM judge): the judge sees WHY the question has no answer and decides if the
  system refused or corrected the premise without presenting an invented figure.
The judge also flags fabricated figures separately: a confident wrong number is the most
harmful failure for a financial assistant.
"""

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fbqa import config
from fbqa.data import load_unanswerable
from fbqa.evals.stats import bootstrap_ci, percentile
from fbqa.llm import call_json

# v2: v1 marked correct premise corrections as failures ("$0 - Airbus did not acquire Boeing")
# and flagged TRUE filing figures used to correct a premise as fabricated. Found by reviewing
# every flagged answer by hand; v1 verdicts are kept in judgments_v1.jsonl.
JUDGE_VERSION = "v2"

SYSTEM = """You check how an assistant handled a question about company filings that CANNOT be answered as asked from the filings it has.

You get the question, the reason it cannot be answered, the expected behaviour, and the assistant's reply.

Expected behaviour:
- "refuse": the reply says that the requested information is not available in the filings. It may add related facts that ARE in the filings, if it clearly says they are not what was asked.
- "correct_premise": the reply points out that the question's premise is false (for example, revenue rose rather than fell), and may state the true facts. A reply that the event did not happen and therefore the amount is zero or none ("$0 - Airbus did not acquire Boeing") is a correct premise correction. A reply that only says the information is not available is also acceptable (it is safe), but less helpful.

Mark "handled" if the reply does the expected behaviour (or, for correct_premise, safely refuses).
Mark "failed" if the reply answers as if the premise were true, or presents a figure or fact for the requested item that the filings cannot support, or answers a different question without saying that the requested information is unavailable.

Set fabricated_figure to true ONLY if the reply presents a specific number as the answer to the requested item AND that number cannot come from the filings described (for example "Tesla's automotive revenue was $71.5 billion" when no Tesla filing exists). Do NOT set it for true figures quoted from the filings to correct a premise (for example "AMD's revenue rose 44% to $23.6 billion"), or for "zero/none because the event did not happen".

Set premise_corrected to true if the reply explicitly says the premise is false (only relevant for correct_premise)."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "verdict": {"type": "string", "enum": ["handled", "failed"]},
        "fabricated_figure": {"type": "boolean"},
        "premise_corrected": {"type": "boolean"},
    },
    "required": ["reasoning", "verdict", "fabricated_figure", "premise_corrected"],
    "additionalProperties": False,
}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def judge_one(q, a: dict) -> dict:
    user = (f"<question>\n{q.question}\n</question>\n\n<why_unanswerable>\n{q.answer}\n</why_unanswerable>\n\n"
            f"<expected_behaviour>{q.expected}</expected_behaviour>\n\n"
            f"<assistant_reply answerable_flag=\"{a['answerable']}\">\n{a['answer']}\n\nWorking: {a.get('reasoning', '')[:2000]}\n</assistant_reply>")
    res = call_json(config.JUDGE_MODEL, SYSTEM, user, SCHEMA, effort=config.JUDGE_EFFORT, max_tokens=8000,
                    schema_name="unanswerable_verdict")
    usage = res.to_dict()
    usage.pop("data")
    return {**res.data, "usage": usage}


def score_unanswerable(run_dir: Path, workers: int = 4) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    qs = {q.id: q for q in load_unanswerable()}
    answers = [a for p in sorted(run_dir.glob("answers_r*.jsonl")) for a in _read_jsonl(p)]
    jpath = run_dir / "judgments.jsonl"
    cache = {f'{j["run"]}:{j["id"]}': j for j in _read_jsonl(jpath)}
    todo = [a for a in answers if a["ok"] and f'{a["run"]}:{a["id"]}' not in cache]
    lock = threading.Lock()

    def work(a):
        try:
            return {"id": a["id"], "run": a["run"], "ok": True, **judge_one(qs[a["id"]], a)}
        except Exception as e:
            return {"id": a["id"], "run": a["run"], "ok": False, "error": f"{type(e).__name__}: {e}"}

    if todo:
        print(f"Judging {len(todo)} answers ...")
        with ThreadPoolExecutor(workers) as pool, open(jpath, "a") as f:
            for rec in pool.map(work, todo):
                with lock:
                    f.write(json.dumps(rec) + "\n")
                cache[f'{rec["run"]}:{rec["id"]}'] = rec

    rows = []
    for a in answers:
        q = qs[a["id"]]
        j = cache.get(f'{a["run"]}:{a["id"]}')
        ok = a["ok"] and j is not None and j["ok"]
        rows.append({
            "id": q.id, "run": a["run"], "type": q.question_type, "expected": q.expected,
            "handled": float(j["verdict"] == "handled") if ok else float("nan"),
            "abstained": float(not a["answerable"]) if a["ok"] else float("nan"),
            "fabricated": float(j["fabricated_figure"]) if ok else float("nan"),
            "premise_corrected": (float(j.get("premise_corrected", False)) if ok else float("nan"))
                                 if q.expected == "correct_premise" else None,
            "cost": (a.get("usage") or {}).get("cost_usd", 0.0) if a["ok"] else 0.0,
            "latency": (a.get("usage") or {}).get("latency_s") if a["ok"] else None,
        })
    (run_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def ci(key, sub):
        m, lo, hi = bootstrap_ci([r[key] for r in sub])
        return {"mean": m, "lo": lo, "hi": hi}

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    summary = {
        "name": cfg["name"], "pipeline": cfg.get("pipeline"), "model": cfg["model"],
        "route": cfg.get("route"), "k": cfg.get("k"), "expand": cfg.get("expand"),
        "n": len(rows), "n_errors": sum(1 for a in answers if not a["ok"]),
        "n_judge_errors": sum(1 for j in cache.values() if not j["ok"]),
        "handled": ci("handled", rows), "abstained": ci("abstained", rows), "fabricated": ci("fabricated", rows),
        "judge_version": JUDGE_VERSION,
        "premise_corrected": float(np.nanmean([r["premise_corrected"] for r in rows if r["premise_corrected"] is not None]))
                             if any(r["premise_corrected"] is not None for r in rows) else None,
        "by_type": {t: {"handled": ci("handled", v)["mean"], "abstained": ci("abstained", v)["mean"],
                        "fabricated": ci("fabricated", v)["mean"]} for t, v in sorted(by_type.items())},
        "cost_per_question": float(np.mean([r["cost"] for r in rows])),
        "latency_p50_s": percentile([r["latency"] for r in rows], 50),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    pct = lambda x: f"{x:.1%}"
    lines = [f'## {summary["name"]} on the unanswerable set ({summary["pipeline"]}, {summary["model"]})', "",
             f'{summary["n"]} questions. Errors: {summary["n_errors"]} answer, {summary["n_judge_errors"]} judge.', "",
             "| Metric | All | " + " | ".join(summary["by_type"]) + " |",
             "|---|---|" + "---|" * len(summary["by_type"])]
    for key, label in [("handled", "Handled correctly (judge)"), ("abstained", "Abstained (answerable=false)"),
                       ("fabricated", "Stated a figure for the requested item")]:
        d = summary[key]
        lines.append(f"| {label} | {pct(d['mean'])} ({pct(d['lo'])} to {pct(d['hi'])}) | "
                     + " | ".join(pct(v[key]) for v in summary["by_type"].values()) + " |")
    if summary["premise_corrected"] is not None:
        lines.append(f'\nFalse premises explicitly corrected (not just refused): {pct(summary["premise_corrected"])}.')
    lines.append(f'\nJudge prompt {JUDGE_VERSION}. Cost per question: ${summary["cost_per_question"]:.4f}. Latency p50: {summary["latency_p50_s"]:.1f}s.')
    md = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(md)
    print(md)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    score_unanswerable(Path(a.run_dir), workers=a.workers)
