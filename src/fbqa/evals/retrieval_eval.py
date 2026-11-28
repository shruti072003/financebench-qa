"""Measure retrieval alone. No LLM calls, so it is free and runs in about a minute.

Why it matters: if the evidence page is not in the top-k chunks, the model cannot answer
from evidence. Retrieval recall is the ceiling on answer accuracy.

Usage:
    uv run python -m fbqa.evals.retrieval_eval --ks 1 4 8 16 32
"""

import argparse
import json
import time

import numpy as np

from fbqa import config
from fbqa.data import load_questions
from fbqa.evals.stats import bootstrap_ci
from fbqa.retrieval.dense import search


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    args = ap.parse_args()
    max_k = max(args.ks)

    qs = load_questions()
    page_hit = {k: [] for k in args.ks}  # any evidence page in top-k
    doc_hit = {k: [] for k in args.ks}   # the right document in top-k
    rr = []                              # reciprocal rank of the first evidence page
    t0 = time.time()
    for q in qs:
        hits = search(q.question, k=max_k)
        ranks = [i for i, h in enumerate(hits, 1) if (h.doc_name, h.page) in q.evidence_pages]
        rr.append(1 / ranks[0] if ranks else 0.0)
        for k in args.ks:
            page_hit[k].append(float(bool(ranks) and ranks[0] <= k))
            doc_hit[k].append(float(any(h.doc_name == q.doc_name for h in hits[:k])))
    elapsed = time.time() - t0

    print(f"\n{len(qs)} questions, embed={config.EMBED_MODEL}, chunk={config.CHUNK_CHARS}/{config.CHUNK_OVERLAP}, "
          f"{elapsed / len(qs) * 1000:.0f} ms/query\n")
    print("| k | evidence page in top-k (95% CI) | right document in top-k |")
    print("|---|---|---|")
    out = {"embed_model": config.EMBED_MODEL, "chunk_chars": config.CHUNK_CHARS, "results": {}}
    for k in args.ks:
        m, lo, hi = bootstrap_ci(page_hit[k])
        d = float(np.mean(doc_hit[k]))
        print(f"| {k} | {m:.1%} ({lo:.1%}-{hi:.1%}) | {d:.1%} |")
        out["results"][k] = {"page_hit": m, "ci": [lo, hi], "doc_hit": d}
    out["mrr"] = float(np.mean(rr))
    print(f"\nMRR@{max_k} = {out['mrr']:.3f}")

    config.RUNS_DIR.mkdir(exist_ok=True)
    path = config.RUNS_DIR / f"retrieval_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
