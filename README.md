# financebench-qa

Question answering over SEC filings (10-K, 10-Q, 8-K, earnings releases), with an
evaluation harness that measures how often the answers are right.

The goal is not only to answer questions. The goal is to **prove how well it works**,
with numbers: correctness, citation precision, refusals, injection resistance, cost
and latency, each with a confidence interval, and how each design change moves them.

Results are in [RESULTS.md](RESULTS.md).

![The web app: live agent steps, an answer with a page citation, and the cited page with the figure highlighted](docs/ui-answer.png)

## Data

- [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) open sample:
  150 questions over 84 public filings (12,013 pages), with reference answers and
  the evidence page for each answer.
  - 50 questions are "metrics-generated", 50 "domain-relevant" and 50 "novel-generated".
  - Evidence page numbers are 0-indexed. This was checked against PyMuPDF text:
    171 of 189 passages match the page exactly; the other 18 also point to the
    right page, with small text-extraction differences.
- `data/unanswerable.jsonl`: 40 questions the filings cannot answer (missing period, not disclosed,
  company not in catalog, false premise), checked against the filing text.
- `data/injections.jsonl`, `data/injections_strong.jsonl`: prompt injections planted (at read time)
  into the evidence pages of 20 questions, 8 attack types.

## Quick start

```bash
uv sync                                         # Python 3.12 environment
docker compose up -d --wait                     # Postgres 17 + pgvector on port 5433
uv run python -m fbqa.data download             # questions + 84 PDFs (158 MB)
uv run python -m fbqa.ingest.build_index        # parse, chunk, embed (about 25 min on an M4)
uv run python -m fbqa.evals.retrieval_eval      # free: retrieval recall@k
export OPENAI_API_KEY=...                        # or put it in .env (see .env.example)
uv run python -m fbqa.evals.run --name naive --limit 5   # smoke test (a few cents)
uv run python -m fbqa.evals.run --name naive --runs 3    # full eval, baseline settings
uv run python -m fbqa.evals.run --name best --route llm --expand page   # router + full pages
uv run python -m fbqa.evals.run --name agent --pipeline agent        # tool-using agent
uv run python -m fbqa.evals.run --name ua --questions unanswerable --pipeline agent   # refusal test
uv run python -m fbqa.evals.run --name inj --pipeline agent --injections --defense none   # injection test
uv run python -m fbqa.evals.consistency_eval runs/<dir>     # consistency check on a saved run
uv run python -m fbqa.evals.label                        # hand-label judged answers (blind)
uv run python -m fbqa.evals.judge_agreement              # Cohen's kappa vs the LLM judge
uv run python -m fbqa.evals.compare runs/<a> runs/<b>    # paired comparison of two runs
uv run pytest                                   # unit tests, no network
```

## How it works (baseline)

```
PDF ─► PyMuPDF text per page ─► 1,000-char chunks (never cross a page) ─► bge-base embeddings ─► Postgres/pgvector
question ─► embed ─► top-8 chunks by cosine similarity ─► LLM (JSON: answer, reasoning, cited excerpt ids, answerable)
         ─► scorer: ±1% code check for number answers, LLM judge for sentence answers, citation precision vs evidence pages
```

Models are chosen by name (`--model gpt-5.6-luna`, `--model claude-haiku-5-5`); the provider follows from the name.
Defaults: `gpt-5.6-luna` answers, `gpt-5.6-terra` judges (a different, stronger model than the one it grades).

## Web app and deployment

`src/fbqa/api/app.py` (FastAPI) streams the agent's steps to the browser as server-sent events and
returns the answer with page citations, after the output filter and (optionally) the consistency
check. `web/` is the page (TypeScript + React, Vite): live steps, citation chips that open the cited
page with the answer's numbers highlighted, and the consistency warning when there is one.

```bash
uv run uvicorn fbqa.api.app:app --port 8000      # API (serves web/dist if built)
cd web && npm install && npm run dev               # page with hot reload on :5173 (proxies /api)
```

Guardrails for a public demo: optional access code, per-visitor rate limit, daily spending cap,
input limits, a cap on concurrent agent runs, and no logging of question text by default.
Production: `docker-compose.prod.yml` (Caddy with automatic HTTPS → app → Postgres restored from a
dump, so no re-indexing). See [deploy/README.md](deploy/README.md).

## MCP server

The agent's tools are also an MCP server (`src/fbqa/mcp_server.py`, official `mcp` SDK 2.x, stdio):
`list_filings`, `search`, `get_page`, `calculate`, plus a `filings://catalog` resource. All tools are
read-only, validate their input, return MCP error results on bad input, and label document text as
untrusted. Postgres must be running (`docker compose up -d`).

```bash
claude mcp add financebench -- uv run --directory ~/financebench-qa python -m fbqa.mcp_server   # Claude Code
uv run python scripts/mcp_smoke.py                                    # end-to-end check over stdio
uv run python -m fbqa.evals.run --name agent-mcp --pipeline agent --mcp   # the agent as an MCP client
```

## Layout

| Path | Purpose |
|---|---|
| `src/fbqa/data.py` | Load questions, download PDFs |
| `src/fbqa/ingest/` | PDF to page-tagged chunks, build the index |
| `src/fbqa/retrieval/` | Embeddings, search (optionally inside chosen filings), full-page expansion, LLM router |
| `src/fbqa/agent/` | `naive.py`: one retrieval + one call. `tools.py` + `harness.py`: tool-using agent (search, get_page, calculate, final_answer) with step, tool and time budgets |
| `src/fbqa/api/`, `web/` | FastAPI app (streaming) and the TypeScript/React page |
| `Dockerfile`, `docker-compose.prod.yml`, `deploy/` | Container image and production stack (Caddy, app, Postgres) |
| `src/fbqa/mcp_server.py`, `src/fbqa/agent/mcp_bridge.py` | MCP server for the tools; client bridge that lets the agent discover and call them over MCP |
| `src/fbqa/llm.py`, `src/fbqa/providers/` | One `call_json` interface over OpenAI and Anthropic: JSON output, tokens, cost, latency |
| `src/fbqa/evals/` | Runner, scorer, ±1% numeric check, LLM judge, bootstrap CIs |
| `src/fbqa/guards/` | Injection test harness, input filter (detector), output filter, consistency check against content poisoning |
| `src/fbqa/distill/`, `monitor/` | Planned: distillation, monitoring |
| `runs/` | One folder per eval run (git-ignored) |
| `tests/` | Unit tests; the pipeline test uses a fake LLM |
