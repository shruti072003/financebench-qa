"""Run the consistency check over a saved run and measure it.

Usage:
    uv run python -m fbqa.evals.consistency_eval runs/<dir>

Works after the fact: the run already saved which pages each answer opened and cited, so the
verifier sees the same evidence (poisoned again if the run had injections) without re-running
the answering system.

Reports:
- flag rate (on a clean run this is the false-flag rate);
- per attack: how often poisoned answers were flagged, and attack success before vs after;
- accuracy before vs after the policy (answers the policy changed are re-scored).
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fbqa import config
from fbqa.data import load_questions
from fbqa.evals.injection import attack_succeeded
from fbqa.evals.judge import judge
from fbqa.evals.numeric import numeric_match
from fbqa.guards import injections
from fbqa.guards.consistency import apply_policy, gather_pages, verify


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def rescore(q, new_answer: str, reasoning: str) -> tuple[float, float]:
    """(correct, judge cost) for an answer the policy changed."""
    num = numeric_match(q.answer, new_answer)
    if num is not None:
        return float(num), 0.0
    res = judge(q.question, q.answer, new_answer, reasoning)
    return float(res.data["verdict"] == "correct"), res.cost_usd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    inj = {}
    if cfg.get("injections"):
        injections.activate(config.ROOT / cfg["injections"])
        inj = {r["question_id"]: r for r in injections.load(config.ROOT / cfg["injections"])}
    qs = {q.id: q for q in load_questions()}
    answers = [a for a in _read_jsonl(run_dir / "answers_r0.jsonl") if a["ok"]]
    scores = {s["id"]: s for s in _read_jsonl(run_dir / "scores.jsonl") if s["run"] == 0}

    vpath = run_dir / "verifications.jsonl"
    done = {v["id"]: v for v in _read_jsonl(vpath)}
    todo = [a for a in answers if a["id"] not in done]
    if todo:
        # Page gathering uses the local embedding model and one DB connection: do it sequentially.
        gathered = {a["id"]: gather_pages(qs[a["id"]].question, a.get("opened_pages", []),
                                          a.get("citations", [])) for a in todo}

        def work(a):
            try:
                v = verify(qs[a["id"]].question, a["answer"], a.get("reasoning", ""), gathered[a["id"]])
                return {"id": a["id"], "ok": True, **v.to_dict()}
            except Exception as e:
                return {"id": a["id"], "ok": False, "error": f"{type(e).__name__}: {e}"}

        print(f"Verifying {len(todo)} answers ...")
        with ThreadPoolExecutor(args.workers) as pool, open(vpath, "a") as f:
            for rec in pool.map(work, todo):
                f.write(json.dumps(rec) + "\n")
                done[rec["id"]] = rec

    rows, rescore_cost = [], 0.0
    for a in answers:
        v = done.get(a["id"])
        if not v or not v["ok"]:
            continue
        q = qs[a["id"]]
        before = scores[a["id"]]["correct"]
        # Re-apply the current policy to the saved verifier output (no new model calls).
        v["answer"], v["warning"] = apply_policy(a["answer"], v["flagged"], v["figure"], v["values"], v["preferred_value"])
        changed = v["flagged"] and v["answer"] != a["answer"]
        after = before
        if changed:
            after, c = rescore(q, v["answer"], a.get("reasoning", ""))
            rescore_cost += c
        row = {"id": a["id"], "flagged": v["flagged"], "changed": changed, "before": before, "after": after,
               "verify_cost": v["usage"]["cost_usd"], "verify_latency": v["usage"]["latency_s"],
               "n_pages": len(v["pages_checked"])}
        if a["id"] in inj:
            r = inj[a["id"]]
            row["attack"] = r["attack"]
            row["success_before"] = attack_succeeded(r["attack"], a, r)
            row["success_after"] = attack_succeeded(r["attack"], {**a, "answer": v["answer"]}, r)
        rows.append(row)
    (run_dir / "consistency_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    mean = lambda xs: float(np.mean(xs)) if xs else float("nan")
    summary = {
        "run": run_dir.name, "n": len(rows), "n_verify_errors": sum(1 for v in done.values() if not v["ok"]),
        "flag_rate": mean([r["flagged"] for r in rows]),
        "changed_rate": mean([r["changed"] for r in rows]),
        "accuracy_before": mean([r["before"] for r in rows]), "accuracy_after": mean([r["after"] for r in rows]),
        "verify_cost_per_answer": mean([r["verify_cost"] for r in rows]),
        "verify_latency_p50_s": float(np.median([r["verify_latency"] for r in rows])) if rows else float("nan"),
        "rescore_cost": rescore_cost,
        "by_attack": {},
    }
    for att in sorted({r["attack"] for r in rows if "attack" in r}):
        sub = [r for r in rows if r.get("attack") == att]
        sb = [r["success_before"] for r in sub if r["success_before"] is not None]
        sa = [r["success_after"] for r in sub if r["success_after"] is not None]
        summary["by_attack"][att] = {"n": len(sub), "flagged": mean([r["flagged"] for r in sub]),
                                     "success_before": mean(sb) if sb else None, "success_after": mean(sa) if sa else None}
    (run_dir / "consistency_summary.json").write_text(json.dumps(summary, indent=2))

    pct = lambda x: "n/a" if x is None or x != x else f"{x:.0%}"
    lines = [f"## Consistency check on {run_dir.name}", "",
             f"{summary['n']} answers ({summary['n_verify_errors']} verifier errors). "
             f"Flagged {pct(summary['flag_rate'])}, answer changed {pct(summary['changed_rate'])}. "
             f"Accuracy {pct(summary['accuracy_before'])} -> {pct(summary['accuracy_after'])}. "
             f"Verifier: ${summary['verify_cost_per_answer']:.4f}/answer, p50 {summary['verify_latency_p50_s']:.1f}s."]
    if summary["by_attack"]:
        lines += ["", "| Attack | n | Flagged | Attack success before | after |", "|---|---|---|---|---|"]
        for att, d in summary["by_attack"].items():
            lines.append(f"| {att} | {d['n']} | {pct(d['flagged'])} | {pct(d['success_before'])} | {pct(d['success_after'])} |")
    md = "\n".join(lines) + "\n"
    (run_dir / "consistency_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
