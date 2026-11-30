"""Measure retrieval alone. No LLM calls, so it is free.

Why it matters: if the evidence page is not in the top-k chunks, the model cannot answer
from evidence. Retrieval recall is the ceiling on answer accuracy.

Usage:
    uv run python -m fbqa.evals.retrieval_eval                          # dense, all filings
    uv run python -m fbqa.evals.retrieval_eval --modes dense keyword hybrid
    uv run python -m fbqa.evals.retrieval_eval --modes hybrid --rerank --routes-from runs/<dir>

--routes-from reuses the filings a router picked in an earlier run (saved in its
retrieval.jsonl), so routed retrieval can be compared for free.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fbqa import config
from fbqa.data import load_questions
from fbqa.evals.stats import bootstrap_ci
from fbqa.retrieval.pipeline import MODES, retrieve


def load_routes(run_dir: str | None) -> dict[str, list[str]]:
    if not run_dir:
        return {}
    out = {}
    for line in (Path(run_dir) / "retrieval.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "route" in r:
            out[r["id"]] = r["route"]["doc_names"]
    return out


def evaluate(mode: str, rerank: bool, ks: list[int], routes: dict, candidates: int) -> dict:
    qs = load_questions()
    max_k = max(ks)
    page_hit = {k: [] for k in ks}
    times = []
    for q in qs:
        t0 = time.perf_counter()
        hits = retrieve(q.question, k=max_k, doc_names=routes.get(q.id) or None, mode=mode,
                        rerank=rerank, candidates=max(candidates, max_k))
        times.append(time.perf_counter() - t0)
        ranks = [i for i, h in enumerate(hits, 1) if (h.doc_name, h.page) in q.evidence_pages]
        for k in ks:
            page_hit[k].append(float(bool(ranks) and ranks[0] <= k))
    res = {"mode": mode, "rerank": rerank, "routed": bool(routes), "candidates": candidates,
           "ms_per_query_p50": float(np.median(times) * 1000), "recall": {}}
    for k in ks:
        m, lo, hi = bootstrap_ci(page_hit[k])
        res["recall"][k] = {"mean": m, "lo": lo, "hi": hi}
    res["per_question_hit_at_8"] = page_hit.get(8)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["dense"], choices=MODES)
    ap.add_argument("--rerank", action="store_true", help="also run each mode with the reranker")
    ap.add_argument("--candidates", type=int, default=50, help="how many candidates the reranker re-scores")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--routes-from", help="run folder whose router picks to reuse")
    args = ap.parse_args()
    routes = load_routes(args.routes_from)

    configs = [(m, False) for m in args.modes] + ([(m, True) for m in args.modes] if args.rerank else [])
    results = []
    for mode, rr in configs:
        print(f"... {mode}{' + rerank' if rr else ''}", flush=True)
        results.append(evaluate(mode, rr, args.ks, routes, args.candidates))

    print(f"\n150 questions, routed={'yes (' + args.routes_from + ')' if routes else 'no'}, "
          f"chunk={config.CHUNK_CHARS}/{config.CHUNK_OVERLAP}\n")
    print("| Retrieval | " + " | ".join(f"recall@{k}" for k in args.ks) + " | ms/query |")
    print("|---|" + "---|" * (len(args.ks) + 1))
    for r in results:
        name = r["mode"] + (" + rerank" if r["rerank"] else "")
        cells = [f'{r["recall"][k]["mean"]:.1%}' for k in args.ks]
        if 8 in args.ks:
            i = args.ks.index(8)
            cells[i] = f'{r["recall"][8]["mean"]:.1%} ({r["recall"][8]["lo"]:.1%}-{r["recall"][8]["hi"]:.1%})'
        print(f"| {name} | " + " | ".join(cells) + f' | {r["ms_per_query_p50"]:.0f} |')

    config.RUNS_DIR.mkdir(exist_ok=True)
    path = config.RUNS_DIR / f"retrieval_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"routes_from": args.routes_from, "results": results}, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
