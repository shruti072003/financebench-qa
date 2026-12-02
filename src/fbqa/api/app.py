"""Web API: ask a question, watch the agent work, get an answer with clickable page citations.

Run locally:
    uv run uvicorn fbqa.api.app:app --port 8000

Endpoints
    GET  /api/health                     database and model status
    GET  /api/filings                    the filing catalog
    GET  /api/page?filing=..&page=..     one page of a filing (1-indexed), for citation links
    POST /api/ask  {question, verify}    server-sent events: "step" per agent turn, then "answer"
    /                                    the web page (web/dist), if it has been built

A public demo spends money on the operator's OpenAI key, so the API has guardrails:
- ACCESS_CODE (env): if set, /api/ask needs the header X-Access-Code.
- RATE_LIMIT_PER_HOUR (env, default 20): questions per client per hour.
- DAILY_BUDGET_USD (env, default 2.00): /api/ask stops for the day when the estimate is reached.
- MAX_CONCURRENT (env, default 4): agent runs at the same time; more wait.
- Questions: 5 to 500 characters. Answers pass through the output filter (no links or images),
  and, if verify is on, through the consistency check against content poisoning.
- Privacy: question text is not logged unless LOG_QUESTIONS=1.
Limits are kept in memory: right for one instance; several instances would need a shared store.
"""

import asyncio
import hmac
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fbqa import config
from fbqa.agent import tools
from fbqa.agent.harness import AgentConfig, run_agent
from fbqa.guards.consistency import gather_pages, verify
from fbqa.guards.detector import guard_output

log = logging.getLogger("fbqa.api")
logging.basicConfig(level=logging.INFO)

ACCESS_CODE = os.getenv("ACCESS_CODE", "")
RATE_LIMIT_PER_HOUR = int(os.getenv("RATE_LIMIT_PER_HOUR", "20"))
DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD", "2.00"))
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "4"))
TRUST_PROXY = os.getenv("TRUST_PROXY", "0") == "1"
LOG_QUESTIONS = os.getenv("LOG_QUESTIONS", "0") == "1"
EST_COST_PER_QUESTION = 0.01  # reserved before a run; replaced by the real cost after it
WEB_DIST = config.ROOT / "web" / "dist"


class Guard:
    """In-memory rate limit and daily budget."""

    def __init__(self):
        self.lock = threading.Lock()
        self.hits: dict[str, deque] = defaultdict(deque)
        self.day = ""
        self.spent = 0.0

    def _today(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def check_and_reserve(self, client: str) -> None:
        now = time.time()
        with self.lock:
            q = self.hits[client]
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) >= RATE_LIMIT_PER_HOUR:
                raise HTTPException(429, f"Limit of {RATE_LIMIT_PER_HOUR} questions per hour reached. Try again later.")
            if self.day != self._today():
                self.day, self.spent = self._today(), 0.0
            if self.spent + EST_COST_PER_QUESTION > DAILY_BUDGET_USD:
                raise HTTPException(503, "The daily budget for this demo is used up. Try again tomorrow (UTC).")
            q.append(now)
            self.spent += EST_COST_PER_QUESTION

    def settle(self, actual: float) -> None:
        with self.lock:
            self.spent += actual - EST_COST_PER_QUESTION


guard = Guard()
semaphore: asyncio.Semaphore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global semaphore
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    try:  # warm up so the first visitor does not wait for the model load
        tools.catalog()
        from fbqa.retrieval.embed import embed_query
        embed_query("warm up")
    except Exception as e:
        log.warning("warm-up failed: %s", e)
    yield


app = FastAPI(title="FinanceBench QA", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    verify: bool = True


def client_id(request: Request) -> str:
    if TRUST_PROXY and (fwd := request.headers.get("x-forwarded-for")):
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.get("/api/health")
def health():
    names, _ = tools.catalog()
    return {"ok": True, "filings": len(names), "access_code_required": bool(ACCESS_CODE)}


@app.get("/api/filings")
def filings():
    _, text = tools.catalog()
    rows = [l.split(" | ") for l in text.splitlines()]
    return [{"name": r[0], "company": r[1], "type": r[2], "period": r[3], "pages": int(r[4].split()[0])} for r in rows]


@app.get("/api/page")
def page(filing: str, page: int):
    names, _ = tools.catalog()
    if filing not in names:
        raise HTTPException(404, "unknown filing")
    text = tools.tool_get_page(tools.Session(), filing, page)
    if text.startswith("Error:"):
        raise HTTPException(404, text[len("Error:"):].strip())
    return {"filing": filing, "page": page, "text": text.split("\n", 1)[1] if "\n" in text else text}


def answer_question(question: str, do_verify: bool, on_step) -> dict:
    """The full pipeline for one question; runs in a worker thread."""
    a = run_agent(question, AgentConfig(defense="delimit"), on_step=on_step)
    answer, _ = guard_output(a.answer)
    cost, warning, verified = a.usage["cost_usd"], "", False
    if do_verify and a.answerable and a.citations:
        pages = gather_pages(question, a.opened_pages, a.citations)
        v = verify(question, answer, a.reasoning, pages)
        answer, warning, verified = guard_output(v.answer)[0], v.warning, True
        cost += v.usage["cost_usd"]
    return {
        "answer": answer, "answerable": a.answerable, "reasoning": guard_output(a.reasoning)[0],
        "citations": [{"filing": d, "page": p + 1} for d, p in a.citations],
        "warning": warning, "verified": verified, "stop": a.stop,
        "steps": a.usage["steps"], "tool_calls": a.usage["tool_calls"],
        "cost_usd": round(cost, 5), "latency_s": a.usage["latency_s"],
    }


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/ask")
async def ask(body: AskRequest, request: Request):
    if ACCESS_CODE and not hmac.compare_digest(request.headers.get("x-access-code", ""), ACCESS_CODE):
        raise HTTPException(401, "Access code required.")
    guard.check_and_reserve(client_id(request))
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def on_step(entry: dict) -> None:
        msg = {"step": entry["step"] + 1, "tools": [{"tool": c["tool"], "args": c["args"]} for c in entry["calls"]]}
        loop.call_soon_threadsafe(queue.put_nowait, ("step", msg))

    async def run():
        t0 = time.perf_counter()
        async with semaphore:
            try:
                result = await asyncio.to_thread(answer_question, body.question, body.verify, on_step)
                guard.settle(result["cost_usd"])
                log.info("answered cost=$%.4f latency=%.1fs steps=%s%s", result["cost_usd"], time.perf_counter() - t0,
                         result["steps"], f" q={body.question!r}" if LOG_QUESTIONS else "")
                await queue.put(("answer", result))
            except Exception as e:
                guard.settle(0.0)
                log.exception("ask failed")
                await queue.put(("error", {"message": f"The request failed ({type(e).__name__}). Please try again."}))
        await queue.put(None)

    async def stream():
        task = asyncio.create_task(run())
        try:
            while (item := await queue.get()) is not None:
                yield sse(*item)
        finally:
            await task

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
