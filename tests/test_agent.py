"""Agent tools and harness, tested with a scripted fake model. No network, no database."""

import json
from types import SimpleNamespace as NS

import pytest

from fbqa.agent import harness
from fbqa.agent.tools import CalcError, safe_eval, tool_calculate


# ---------- calculator safety ----------

@pytest.mark.parametrize("expr,val", [("(1577 / 32765) * 100", 1577 / 32765 * 100), ("1,577 + 3", 1580),
                                      ("round(0.0153, 2)", 0.02), ("-(3 - 5) ** 2", -4), ("max(1, 2, 3)", 3), ("1,234,567 / 1,000", 1234.567),
                                      ("round(12.345, 1)", 12.3)])
def test_calculate_allows_arithmetic(expr, val):
    assert safe_eval(expr) == pytest.approx(val)


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "(1).__class__", "a + 1",
                                  "2 ** 1000000", "[1, 2]", "lambda: 1", "True + 1"])
def test_calculate_rejects_code(expr):
    with pytest.raises((CalcError, SyntaxError)):
        safe_eval(expr)


def test_calculate_tool_returns_errors_as_text():
    assert tool_calculate(None, "1/0") == "Error: division by zero"
    assert tool_calculate(None, "open('x')").startswith("Error")


# ---------- harness with a fake model ----------

def call(name, args, cid="c1"):
    return NS(type="function_call", call_id=cid, name=name, arguments=json.dumps(args))


def resp(calls=None, content=None):
    usage = NS(input_tokens=1000, output_tokens=50, input_tokens_details=NS(cached_tokens=0))
    output = list(calls or [])
    if content:
        output.append(NS(type="message", content=content))
    return NS(usage=usage, output=output, output_text=content or "", status="completed")


class FakeClient:
    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.responses = NS(create=self._create)

    def _create(self, **kw):
        # Copy: the harness keeps appending to the same input list after the call.
        self.requests.append({**kw, "input": list(kw["input"])})
        return self.script.pop(0)


@pytest.fixture
def fake_env(monkeypatch):
    monkeypatch.setattr(harness, "catalog", lambda: (["D"], "D | Co | 10k | 2020 | 9 pages"))
    monkeypatch.setattr(harness, "tool_specs", lambda: [])

    def fake_run_tool(session, name, args):
        if name == "search":
            session.seen.add(("D", 4))  # tool showed page 5 (0-indexed 4)
            return "[D p.5] capex 100"
        return "ok"

    monkeypatch.setattr(harness, "run_tool", fake_run_tool)


FINAL = {"reasoning": "r", "answer": "$100", "answerable": True,
         "citations": [{"filing": "D", "page": 5}, {"filing": "D", "page": 9}]}


def test_agent_answers_and_checks_citations(fake_env):
    client = FakeClient([resp([call("search", {"query": "capex", "filings": ["D"]})]),
                         resp([call("final_answer", FINAL, "c2")])])
    a = harness.run_agent("q", harness.AgentConfig(model="gpt-5.6-luna"), client=client)
    assert a.answer == "$100" and a.stop == "final_answer"
    assert a.citations == [("D", 4)]                 # page 5 was seen
    assert a.invalid_citation_ids == ["D:p9"]        # page 9 was never shown
    assert a.usage["tool_calls"] == 1 and a.usage["llm_calls"] == 2
    # the function call and its output were both sent back in the next request
    last = client.requests[1]["input"][-2:]
    assert last[0].type == "function_call" and last[1]["type"] == "function_call_output"


def test_budget_forces_final_answer(fake_env):
    search = resp([call("search", {"query": "x", "filings": []})])
    client = FakeClient([search, search, resp([call("final_answer", FINAL, "c9")])])
    a = harness.run_agent("q", harness.AgentConfig(model="gpt-5.6-luna", max_steps=2), client=client)
    assert a.stop == "forced"
    forced_req = client.requests[2]
    assert forced_req["tool_choice"] == {"type": "function", "name": "final_answer"}
    assert forced_req["input"][-1]["content"] == harness.FORCE_FINAL


def test_tool_budget_blocks_extra_calls(fake_env):
    many = resp([call("search", {"query": "x", "filings": []}, f"c{i}") for i in range(5)])
    client = FakeClient([many, resp([call("final_answer", FINAL, "f")])])
    a = harness.run_agent("q", harness.AgentConfig(model="gpt-5.6-luna", max_tool_calls=3), client=client)
    assert a.usage["tool_calls"] == 3
    tool_msgs = [m for m in client.requests[1]["input"] if isinstance(m, dict) and m.get("type") == "function_call_output"]
    assert len(tool_msgs) == 5 and "budget used up" in tool_msgs[-1]["output"]


def test_no_final_answer_is_reported_not_crashed(fake_env):
    client = FakeClient([resp(content="I think it is 100")] * 3)
    a = harness.run_agent("q", harness.AgentConfig(model="gpt-5.6-luna", max_steps=1), client=client)
    assert a.stop == "no_answer" and a.answerable is False
