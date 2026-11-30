"""Compare two scored runs on the same questions.

Usage:
    uv run python -m fbqa.evals.compare runs/<baseline> runs/<candidate>

Reports the change in each metric with a paired bootstrap CI, and how many questions
got better or worse. If the CI of the change excludes 0, the change is unlikely to be noise.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from fbqa.evals.stats import paired_bootstrap_diff


def per_question(run_dir: Path, key: str) -> dict[str, float]:
    vals = defaultdict(list)
    for line in (run_dir / "scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        v = r.get(key)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        vals[r["id"]].append(float(v))
    return {k: float(np.mean(v)) for k, v in vals.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    a = ap.parse_args()
    base, cand = Path(a.base), Path(a.cand)
    sb = json.loads((base / "summary.json").read_text())
    sc = json.loads((cand / "summary.json").read_text())

    print(f"\nbase: {sb['name']} ({sb['model']}, expand={sb.get('expand', 'none')}, runs={sb['n_runs']})")
    print(f"cand: {sc['name']} ({sc['model']}, expand={sc.get('expand', 'none')}, runs={sc['n_runs']})\n")
    print("| Metric | Base | Candidate | Change (95% paired CI) |")
    print("|---|---|---|---|")
    for key, label in [("correct", "Accuracy"), ("refused", "Refusals"), ("cite_precision", "Citation precision"),
                       ("cite_recall", "Citation recall")]:
        pb, pc = per_question(base, key), per_question(cand, key)
        ids = sorted(set(pb) & set(pc))
        x, y = [pb[i] for i in ids], [pc[i] for i in ids]
        d, lo, hi = paired_bootstrap_diff(x, y)
        print(f"| {label} | {np.mean(x):.1%} | {np.mean(y):.1%} | {d:+.1%} ({lo:+.1%} to {hi:+.1%}) |")

    pb, pc = per_question(base, "correct"), per_question(cand, "correct")
    ids = sorted(set(pb) & set(pc))
    better = sum(1 for i in ids if pc[i] > pb[i])
    worse = sum(1 for i in ids if pc[i] < pb[i])
    print(f"| Questions better / worse / same | | | {better} / {worse} / {len(ids) - better - worse} |")
    print(f"| Answer cost per question | ${sb['answer_cost_per_question']:.4f} | ${sc['answer_cost_per_question']:.4f} | |")
    print(f"| Latency p50 / p95 | {sb['latency_p50_s']:.1f}s / {sb['latency_p95_s']:.1f}s "
          f"| {sc['latency_p50_s']:.1f}s / {sc['latency_p95_s']:.1f}s | |")
    print(f"| Mean input tokens | {sb['mean_input_tokens']:.0f} | {sc['mean_input_tokens']:.0f} | |")


if __name__ == "__main__":
    main()
