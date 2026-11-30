"""Run the pipeline over FinanceBench and save every answer. Then score it.

Usage:
    uv run python -m fbqa.evals.run --name naive --limit 5          # smoke test
    uv run python -m fbqa.evals.run --name naive                    # all 150, one run
    uv run python -m fbqa.evals.run --name naive --runs 3           # 3 runs, for CIs
    uv run python -m fbqa.evals.run --resume runs/<dir>             # finish a crashed run

Each run folder holds: config.json, retrieval.jsonl, answers_r<N>.jsonl, then the
scorer adds judgments.jsonl, scores.jsonl, summary.json and summary.md.
A crash never costs money twice: finished answers are skipped on --resume.
"""

import argparse
import hashlib
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from fbqa import config
from fbqa.agent import naive
from fbqa.agent.harness import AgentConfig, run_agent
from fbqa.data import load_questions, load_unanswerable
from fbqa.guards.injections import activate as activate_injections, load as load_injections
from fbqa.retrieval.dense import Hit, expand_to_pages, search
from fbqa.retrieval.router import route


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "uncommitted"


def _read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="naive")
    ap.add_argument("--questions", choices=["financebench", "unanswerable"], default="financebench",
                    help="unanswerable: the 40 questions the filings cannot answer (data/unanswerable.jsonl)")
    ap.add_argument("--pipeline", choices=["naive", "agent"], default="naive",
                    help="naive: retrieve once, answer once. agent: tool-using agent loop")
    ap.add_argument("--model", default=config.ANSWER_MODEL)
    ap.add_argument("--effort", default=config.ANSWER_EFFORT)
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--expand", choices=["none", "page"], default="none",
                    help="page: give the model the full page of each retrieved chunk")
    ap.add_argument("--route", choices=["none", "llm"], default="none",
                    help="llm: a router model picks the filings to search before retrieval")
    ap.add_argument("--routes-from", help="reuse router picks saved in this run folder (no new router calls)")
    ap.add_argument("--injections", nargs="?", const="data/injections.jsonl",
                    help="plant the prompt injections from this file (default data/injections.jsonl)")
    ap.add_argument("--defense", choices=["none", "delimit", "detect"], default="delimit",
                    help="agent prompt-injection defense")
    ap.add_argument("--mcp", action="store_true", help="agent: call the tools through the MCP server (stdio)")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--ids", nargs="*", help="only these financebench_ids")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", help="existing run folder to finish")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    if args.resume:
        run_dir = Path(args.resume) if Path(args.resume).is_absolute() else config.ROOT / args.resume
        cfg = json.loads((run_dir / "config.json").read_text())
    else:
        run_dir = config.RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.name}"
        run_dir.mkdir(parents=True)
        cfg = {
            "name": args.name, "questions": args.questions, "pipeline": args.pipeline,
            "injections": args.injections, "defense": args.defense, "mcp": args.mcp, "model": args.model, "effort": args.effort,
            "k": args.k, "expand": args.expand, "route": args.route,
            "router_model": config.ROUTER_MODEL if args.route == "llm" else None,
            "routes_from": args.routes_from, "runs": args.runs, "limit": args.limit, "ids": args.ids,
            "embed_model": config.EMBED_MODEL, "chunk_chars": config.CHUNK_CHARS,
            "chunk_overlap": config.CHUNK_OVERLAP, "judge_model": config.JUDGE_MODEL,
            # A hash of the prompt: if the prompt changes, results are not comparable.
            "prompt_sha": hashlib.sha256(naive.SYSTEM.encode()).hexdigest()[:10],
            "git_commit": _git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    qs = load_unanswerable() if cfg.get("questions") == "unanswerable" else load_questions()
    if cfg.get("injections"):
        inj_path = config.ROOT / cfg["injections"]
        activate_injections(inj_path)
        if not cfg.get("ids"):  # by default, only the questions whose evidence page is poisoned
            cfg["ids"] = [r["question_id"] for r in load_injections(inj_path)]
    if cfg.get("ids"):
        qs = [q for q in qs if q.id in set(cfg["ids"])]
    if cfg.get("limit"):
        qs = qs[: cfg["limit"]]
    if not qs:
        raise SystemExit(f"No questions selected (ids={cfg.get('ids')}). Check --ids / --limit.")

    # Stage 1: retrieval. It runs once and all runs share it, so every run answers from
    # the same context and run-to-run differences come only from the answer model.
    ret_path = run_dir / "retrieval.jsonl"
    retrieved = {r["id"]: [Hit(**h) for h in r["hits"]] for r in _read_jsonl(ret_path)}
    todo = [q for q in qs if q.id not in retrieved] if cfg.get("pipeline", "naive") == "naive" else []
    if todo:
        routes = {}
        if cfg.get("routes_from"):
            # Reused picks keep the router fixed, so a comparison isolates the other change.
            src = Path(cfg["routes_from"])
            src = src if src.is_absolute() else config.ROOT / src
            for r in _read_jsonl(src / "retrieval.jsonl"):
                if "route" in r:
                    routes[r["id"]] = {**r["route"], "usage": {}}  # reused: no new cost
        elif cfg.get("route") == "llm":
            # Router calls go over the network, so they run in parallel.
            def do_route(q):
                try:
                    return q.id, route(q.question, model=cfg["router_model"]).to_dict()
                except Exception as e:  # a failed route falls back to searching everything
                    return q.id, {"doc_names": [], "reasoning": "", "error": f"{type(e).__name__}: {e}", "usage": {}}
            with ThreadPoolExecutor(args.workers) as pool:
                for qid, rt in tqdm(pool.map(do_route, todo), total=len(todo), desc="route", unit="q"):
                    routes[qid] = rt
        with open(ret_path, "a") as f:
            for q in tqdm(todo, desc="retrieve", unit="q"):
                rt = routes.get(q.id)
                hits = search(q.question, k=cfg["k"], doc_names=(rt or {}).get("doc_names") or None)
                if cfg.get("expand") == "page":
                    hits = expand_to_pages(hits)
                retrieved[q.id] = hits
                rec = {"id": q.id, "hits": [h.to_dict() for h in hits]}
                if rt is not None:
                    rec["route"] = rt
                f.write(json.dumps(rec) + "\n")

    # Stage 2: answers. Network-bound, so several run in parallel.
    lock = threading.Lock()
    bridge = None
    if cfg.get("mcp"):
        from fbqa.agent.mcp_bridge import MCPToolBridge
        bridge = MCPToolBridge()  # one MCP session (one server process) shared by all workers
    for r in range(cfg["runs"]):
        path = run_dir / f"answers_r{r}.jsonl"
        done = {a["id"] for a in _read_jsonl(path)}
        todo = [q for q in qs if q.id not in done]
        if not todo:
            continue

        def work(q):
            t0 = time.perf_counter()
            try:
                if cfg.get("pipeline") == "agent":
                    a = run_agent(q.question, AgentConfig(model=cfg["model"], effort=cfg["effort"],
                                                          defense=cfg.get("defense", "delimit")), mcp=bridge)
                else:
                    a = naive.answer(q.question, retrieved[q.id], model=cfg["model"], effort=cfg["effort"])
                return {"id": q.id, "run": r, "ok": True, **a.to_dict(), "wall_s": time.perf_counter() - t0}
            except Exception as e:  # recorded as an error, never as a wrong answer
                return {"id": q.id, "run": r, "ok": False, "error": f"{type(e).__name__}: {e}",
                        "wall_s": time.perf_counter() - t0}

        with ThreadPoolExecutor(args.workers) as pool, open(path, "a") as f:
            futures = [pool.submit(work, q) for q in todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"answer r{r}", unit="q"):
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
        errors = sum(1 for a in _read_jsonl(path) if not a["ok"])
        if errors:
            print(f"run {r}: {errors} errors (see {path.name}); finish with --resume after fixing the cause")

    if bridge is not None:
        bridge.close()
    print(f"Answers saved in {run_dir}")
    if not args.no_score:
        if cfg.get("questions") == "unanswerable":
            from fbqa.evals.unanswerable import score_unanswerable
            score_unanswerable(run_dir, workers=args.workers)
        else:
            from fbqa.evals.score import score_run
            score_run(run_dir, use_judge=not args.no_judge, workers=args.workers)
            if cfg.get("injections"):
                from fbqa.evals.injection import score_injections
                score_injections(run_dir)


if __name__ == "__main__":
    main()
