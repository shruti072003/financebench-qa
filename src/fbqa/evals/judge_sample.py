"""Draw the stratified sample of judged answers for hand labelling.

Usage:
    uv run python -m fbqa.evals.judge_sample          # writes data/judge_validation/sample.jsonl

Only answers the LLM judge decided (sentence answers; number answers are checked by code).
Strata (judge verdict x whether the system refused), sampled to make the judge's "correct" and
"incorrect" verdicts about equally common, so that kappa is stable. Each stratum keeps its pool
size, so results can be re-weighted to the pool's proportions. At most 2 items per question.
The judge verdict is stored in a separate key file, so the labelling tool never shows it.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from fbqa import config
from fbqa.data import load_questions

RUNS = ["baseline", "page-expand", "route-page", "route-page-k16", "agent"]
TARGETS = {("correct", False): 7, ("correct", True): 43, ("incorrect", True): 42, ("incorrect", False): 8}
OUT_DIR = config.DATA_DIR / "judge_validation"
SEED = 2026


def latest(name: str) -> Path:
    return sorted(config.RUNS_DIR.glob(f"*_{name}"))[-1]


def build_pool() -> list[dict]:
    pool = []
    for name in RUNS:
        d = latest(name)
        scores = {(s["run"], s["id"]): s for s in map(json.loads, (d / "scores.jsonl").read_text().splitlines())}
        answers = {}
        for f in d.glob("answers_r*.jsonl"):
            for a in map(json.loads, f.read_text().splitlines()):
                answers[(a["run"], a["id"])] = a
        for j in map(json.loads, (d / "judgments.jsonl").read_text().splitlines()):
            k = (j["run"], j["id"])
            s = scores.get(k)
            if not (j["ok"] and s and s["method"] == "judge"):
                continue
            a = answers[k]
            refused = not a["answerable"]
            pool.append({"run_dir": d.name, "system": name, "run": j["run"], "question_id": j["id"],
                         "answer": a["answer"], "working": a.get("reasoning", ""),
                         "judge_verdict": j["verdict"], "judge_reasoning": j["reasoning"],
                         "stratum": f'{j["verdict"]}|{"answered" if not refused else "refused"}',
                         "_key": (j["verdict"], not refused)})
    return pool


def main() -> None:
    qs = {q.id: q for q in load_questions()}
    pool = build_pool()
    rng = random.Random(SEED)
    rng.shuffle(pool)
    by_stratum = defaultdict(list)
    for p in pool:
        by_stratum[p["_key"]].append(p)
    picked, per_q, seen_text = [], defaultdict(int), set()
    carry = 0  # a small stratum that runs short passes its shortfall to the next one (same verdict)
    for key, n in TARGETS.items():
        n += carry
        got = 0
        for p in by_stratum[key]:
            text_key = (p["question_id"], " ".join(p["answer"].lower().split()))
            if got == n or per_q[p["question_id"]] >= 2 or text_key in seen_text:
                continue
            picked.append(p)
            per_q[p["question_id"]] += 1
            seen_text.add(text_key)
            got += 1
        carry = n - got
        print(f"{key}: picked {got} of {len(by_stratum[key])} in pool")
    rng.shuffle(picked)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool_sizes = {f'{v}|{"answered" if ans else "refused"}': len(items) for (v, ans), items in by_stratum.items()}
    with open(OUT_DIR / "sample.jsonl", "w") as f, open(OUT_DIR / "judge_key.jsonl", "w") as k:
        for i, p in enumerate(picked, 1):
            q = qs[p["question_id"]]
            item_id = f"jv_{i:03d}"
            # What the labeller sees: no judge verdict, no system name.
            f.write(json.dumps({"id": item_id, "question_id": q.id, "question": q.question, "reference": q.answer,
                                "answer": p["answer"], "working": p["working"]}) + "\n")
            k.write(json.dumps({"id": item_id, "judge_verdict": p["judge_verdict"], "judge_reasoning": p["judge_reasoning"],
                                "stratum": p["stratum"], "system": p["system"], "run_dir": p["run_dir"], "run": p["run"]}) + "\n")
    (OUT_DIR / "strata.json").write_text(json.dumps({"pool_sizes": pool_sizes, "seed": SEED, "runs": RUNS}, indent=2))
    print(f"wrote {len(picked)} items to {OUT_DIR}")


if __name__ == "__main__":
    main()
