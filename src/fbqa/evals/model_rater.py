"""A second model labels the judge-validation sample, blind to the judge's verdict.

Usage:
    uv run python -m fbqa.evals.model_rater --limit 5       # pilot (measure cost)
    uv run python -m fbqa.evals.model_rater                 # all items

This is NOT a human validation. It measures agreement between two models. The rater sees exactly
what a human labeller sees (question, reference, answer; the working only on request is not
available to it, so it gets the answer alone) and the same written criteria as the label tool.

Caveat: the rater (gpt-5.6-sol) and the judge (gpt-5.6-terra) are from the same model family, so
their errors may be correlated, which would make agreement look higher than it is.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from fbqa.evals.judge_sample import OUT_DIR
from fbqa.evals.label import GUIDE
from fbqa.llm import call_json

RATER_MODEL = "gpt-5.6-sol"

SYSTEM = ("You label answers to questions about company financial filings for an evaluation. "
          "Follow these labelling instructions exactly.\n" + GUIDE +
          "\nWrite your reasoning first, then the label.")

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "label": {"type": "string", "enum": ["correct", "incorrect", "unsure"]},
    },
    "required": ["reasoning", "label"],
    "additionalProperties": False,
}


def rate(item: dict, effort: str) -> dict:
    user = (f"QUESTION:\n{item['question']}\n\nREFERENCE ANSWER:\n{item['reference']}\n\n"
            f"SYSTEM ANSWER:\n{item['answer']}")
    res = call_json(RATER_MODEL, SYSTEM, user, SCHEMA, effort=effort, max_tokens=8000, schema_name="label")
    return {"id": item["id"], "label": res.data["label"], "note": res.data["reasoning"][:500],
            "seconds": round(res.latency_s, 1), "labelled_at": "model", "rater": RATER_MODEL,
            "cost_usd": res.cost_usd, "output_tokens": res.output_tokens}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = OUT_DIR / "model_labels_sol.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    items = [json.loads(l) for l in (OUT_DIR / "sample.jsonl").read_text().splitlines()]
    todo = [i for i in items if i["id"] not in done][: args.limit]
    with ThreadPoolExecutor(args.workers) as pool, open(out, "a") as f:
        for rec in pool.map(lambda it: rate(it, args.effort), todo):
            f.write(json.dumps(rec) + "\n")
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    cost = sum(r["cost_usd"] for r in rows)
    print(f"{len(rows)} labelled by {RATER_MODEL}; total cost ${cost:.3f} "
          f"(${cost / len(rows):.4f} per item, mean {sum(r['output_tokens'] for r in rows) / len(rows):.0f} output tokens)")


if __name__ == "__main__":
    main()
