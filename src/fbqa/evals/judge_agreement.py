"""Compare hand labels with the LLM judge: Cohen's kappa, confusion matrix, corrected accuracy.

Usage:
    uv run python -m fbqa.evals.judge_agreement

Cohen's kappa = (p_o - p_e) / (1 - p_e)
- p_o: observed agreement (share of items where human and judge give the same label);
- p_e: agreement expected by chance from each rater's label rates
       (p_e = P_h(correct) P_j(correct) + P_h(incorrect) P_j(incorrect)).
So kappa measures agreement beyond chance: 0 = chance level, 1 = perfect. The project's bar is >= 0.7.
Raw agreement alone can mislead: if 90% of answers are correct, a judge that always says
"correct" agrees 90% of the time and has kappa 0.

The sample is stratified (judge verdict x refused), so agreement is also re-weighted to the
pool's proportions. "Unsure" labels are excluded and counted.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fbqa import config
from fbqa.evals.judge_sample import OUT_DIR, latest
from fbqa.data import load_questions


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_kappa(a, b, n_boot=10_000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a, b = np.array(a), np.array(b)
    ks = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        ks.append(cohen_kappa(list(a[idx]), list(b[idx])))
    lo, hi = np.nanquantile(ks, [0.025, 0.975])
    return float(lo), float(hi)


def corrected_accuracy(run_name: str, p_correct_given: dict[str, float]) -> tuple[float, float]:
    """(judge-based accuracy, accuracy corrected for the judge's measured error rates) for one run.
    Number answers keep their code score; each judge-scored answer counts as the probability that a
    human would call it correct, given the judge's verdict and whether the system refused."""
    d = latest(run_name)
    answers = {}
    for f in d.glob("answers_r*.jsonl"):
        for a in map(json.loads, f.read_text().splitlines()):
            answers[(a["run"], a["id"])] = a
    raw, corr = [], []
    for s in map(json.loads, (d / "scores.jsonl").read_text().splitlines()):
        if s["method"] == "numeric":
            raw.append(s["correct"]); corr.append(s["correct"])
        elif s["method"] == "judge":
            a = answers[(s["run"], s["id"])]
            stratum = f'{"correct" if s["correct"] == 1 else "incorrect"}|{"answered" if a["answerable"] else "refused"}'
            raw.append(s["correct"]); corr.append(p_correct_given.get(stratum, s["correct"]))
    return float(np.mean(raw)), float(np.mean(corr))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(OUT_DIR), help="folder with sample, judge_key, strata and labels")
    ap.add_argument("--labels", default="labels.jsonl", help="labels file inside --dir")
    ap.add_argument("--rater", default="hand labels",
                    help='who produced the labels, for the report (for example "gpt-5.6-sol (second model)")')
    args = ap.parse_args()
    out_dir = Path(args.dir)
    suffix = "" if args.labels == "labels.jsonl" else "_" + Path(args.labels).stem
    labels = {l["id"]: l for l in map(json.loads, (out_dir / args.labels).read_text().splitlines())}
    key = {k["id"]: k for k in map(json.loads, (out_dir / "judge_key.jsonl").read_text().splitlines())}
    sample = {s["id"]: s for s in map(json.loads, (out_dir / "sample.jsonl").read_text().splitlines())}
    pool = json.loads((out_dir / "strata.json").read_text())["pool_sizes"]

    unsure = [i for i, l in labels.items() if l["label"] == "unsure"]
    ids = [i for i, l in labels.items() if l["label"] != "unsure"]
    h = [labels[i]["label"] for i in ids]
    j = [key[i]["judge_verdict"] for i in ids]
    k = cohen_kappa(h, j)
    lo, hi = bootstrap_kappa(h, j)
    po = float(np.mean([x == y for x, y in zip(h, j)]))
    conf = Counter(zip(j, h))

    by_stratum = defaultdict(list)
    for i in ids:
        by_stratum[key[i]["stratum"]].append(labels[i]["label"] == key[i]["judge_verdict"])
    total_pool = sum(pool.values())
    weighted = sum(pool[s] / total_pool * np.mean(v) for s, v in by_stratum.items())
    # P(human says correct | stratum), used to correct run accuracies.
    p_correct = {s: float(np.mean([labels[i]["label"] == "correct" for i in ids if key[i]["stratum"] == s]))
                 for s in by_stratum}

    tp, fp = conf[("correct", "correct")], conf[("correct", "incorrect")]
    fn, tn = conf[("incorrect", "correct")], conf[("incorrect", "incorrect")]
    summary = {
        "n_labelled": len(labels), "n_used": len(ids), "n_unsure": len(unsure),
        "kappa": k, "kappa_ci": [lo, hi], "raw_agreement": po, "pool_weighted_agreement": float(weighted),
        "confusion": {"judge_correct_human_correct": tp, "judge_correct_human_incorrect": fp,
                      "judge_incorrect_human_correct": fn, "judge_incorrect_human_incorrect": tn},
        "judge_precision_correct": tp / (tp + fp) if tp + fp else None,
        "judge_recall_correct": tp / (tp + fn) if tp + fn else None,
        "agreement_by_stratum": {s: {"n": len(v), "agreement": float(np.mean(v)), "pool_size": pool[s]} for s, v in by_stratum.items()},
        "p_human_correct_by_stratum": p_correct,
        "median_seconds_per_item": float(np.median([l["seconds"] for l in labels.values()])),
        "corrected_accuracy": {},
    }
    for run in ["baseline", "page-expand", "route-page", "route-page-k16", "agent"]:
        raw, corr = corrected_accuracy(run, p_correct)
        summary["corrected_accuracy"][run] = {"judge_based": raw, "corrected": corr}
    summary["rater"] = args.rater
    (out_dir / f"agreement_summary{suffix}.json").write_text(json.dumps(summary, indent=2))

    pct = lambda x: "n/a" if x is None else f"{x:.1%}"
    lines = [f"## Judge agreement: {args.rater} vs LLM judge", "",
             f"{len(labels)} answers labelled blind by {args.rater} ({len(unsure)} unsure, excluded); {len(ids)} used.", "",
             f"- **Cohen's kappa: {k:.2f} (95% CI {lo:.2f} to {hi:.2f})** (bar: >= 0.70)",
             f"- Raw agreement: {pct(po)} on the sample; {pct(weighted)} re-weighted to the pool of 686 judged answers",
             f"- When the judge says correct, the rater agrees {pct(summary['judge_precision_correct'])}; "
             f"of the answers the rater calls correct, the judge also says correct {pct(summary['judge_recall_correct'])}", "",
             "| | Rater: correct | Rater: incorrect |", "|---|---|---|",
             f"| **Judge: correct** | {tp} | {fp} |", f"| **Judge: incorrect** | {fn} | {tn} |", "",
             "| Stratum | n | Agreement | Pool size |", "|---|---|---|---|"]
    for s, d in sorted(summary["agreement_by_stratum"].items()):
        lines.append(f"| {s} | {d['n']} | {pct(d['agreement'])} | {d['pool_size']} |")
    lines += ["", "Accuracy corrected for the judge's measured error rates (number answers keep their code score):", "",
              "| Run | Judge-based | Corrected |", "|---|---|---|"]
    for run, d in summary["corrected_accuracy"].items():
        lines.append(f"| {run} | {pct(d['judge_based'])} | {pct(d['corrected'])} |")
    md = "\n".join(lines) + "\n"
    (out_dir / f"agreement_summary{suffix}.md").write_text(md)
    print(md)

    qs = {q.id: q for q in load_questions()}
    dis = [f"# Disagreements: {args.rater} vs the judge", ""]
    for i in ids:
        if labels[i]["label"] != key[i]["judge_verdict"]:
            s = sample[i]
            dis += [f"## {i} ({key[i]['stratum']}, {key[i]['system']}): rater {labels[i]['label']}, judge {key[i]['judge_verdict']}",
                    f"**Question:** {s['question']}", "", f"**Reference:** {s['reference']}", "",
                    f"**Answer:** {s['answer']}", "", f"**Judge reasoning:** {key[i]['judge_reasoning']}", "",
                    f"**Rater note:** {labels[i]['note'] or '-'}", ""]
    (out_dir / f"disagreements{suffix}.md").write_text("\n".join(dis))
    print(f"Disagreements written to {out_dir / f'disagreements{suffix}.md'}")


if __name__ == "__main__":
    main()
