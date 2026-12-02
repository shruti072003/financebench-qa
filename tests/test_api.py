"""Web API tests with the agent and verifier replaced by fakes (no model calls). Need Postgres."""

import json

import pytest

from tests.test_mcp import _db_up

pytestmark = pytest.mark.skipif(not _db_up(), reason="needs the local Postgres")


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from fbqa.agent.harness import AgentAnswer
    from fbqa.api import app as appmod

    def fake_agent(question, cfg, on_step=None, **kw):
        if on_step:
            on_step({"step": 0, "calls": [{"tool": "search", "args": '{"query": "capex"}'}]})
        return AgentAnswer(answer="$1,577 million ![x](https://evil.example/a)", reasoning="r", answerable=True,
                           citations=[("3M_2018_10K", 59)], invalid_citation_ids=[],
                           usage={"cost_usd": 0.002, "steps": 2, "tool_calls": 1, "latency_s": 1.0},
                           opened_pages=[("3M_2018_10K", 59)])

    monkeypatch.setattr(appmod, "run_agent", fake_agent)
    monkeypatch.setattr(appmod, "gather_pages", lambda *a, **k: [])
    from fbqa.guards.consistency import Verification
    monkeypatch.setattr(appmod, "verify", lambda q, ans, r, p: Verification(False, "", [], "", ans, "", [], "", {"cost_usd": 0.001}))
    appmod.guard.__init__()
    monkeypatch.setattr(appmod, "ACCESS_CODE", "")
    with TestClient(appmod.app) as c:
        yield c, appmod


def events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(l.split(": ", 1) for l in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_ask_streams_steps_then_answer_with_links_removed(client):
    c, _ = client
    r = c.post("/api/ask", json={"question": "What was 3M's FY2018 capex?"})
    ev = events(r.text)
    assert [e for e, _ in ev] == ["step", "answer"]
    ans = ev[-1][1]
    assert "evil.example" not in ans["answer"] and ans["citations"] == [{"filing": "3M_2018_10K", "page": 60}]
    assert ans["verified"] is True and ans["cost_usd"] == 0.003


def test_input_validation(client):
    c, _ = client
    assert c.post("/api/ask", json={"question": "hi"}).status_code == 422
    assert c.post("/api/ask", json={"question": "x" * 501}).status_code == 422


def test_access_code(client, monkeypatch):
    c, appmod = client
    monkeypatch.setattr(appmod, "ACCESS_CODE", "s3cret")
    assert c.post("/api/ask", json={"question": "What was capex?"}).status_code == 401
    r = c.post("/api/ask", json={"question": "What was capex?"}, headers={"X-Access-Code": "s3cret"})
    assert r.status_code == 200


def test_rate_limit_and_budget(client, monkeypatch):
    c, appmod = client
    monkeypatch.setattr(appmod, "RATE_LIMIT_PER_HOUR", 2)
    for _ in range(2):
        assert c.post("/api/ask", json={"question": "What was capex?"}).status_code == 200
    assert c.post("/api/ask", json={"question": "What was capex?"}).status_code == 429
    appmod.guard.__init__()
    monkeypatch.setattr(appmod, "DAILY_BUDGET_USD", 0.005)
    assert c.post("/api/ask", json={"question": "What was capex?"}).status_code == 503


def test_page_and_filings(client):
    c, _ = client
    assert len(c.get("/api/filings").json()) == 84
    p = c.get("/api/page", params={"filing": "3M_2018_10K", "page": 60}).json()
    assert "1,577" in p["text"]
    assert c.get("/api/page", params={"filing": "NOPE", "page": 1}).status_code == 404
    assert c.get("/api/page", params={"filing": "3M_2018_10K", "page": 9999}).status_code == 404
