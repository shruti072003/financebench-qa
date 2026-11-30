"""Exercise answer -> score end to end with a fake LLM. No network, no cost."""

import json
import math

import pytest

from fbqa import config
from fbqa.agent import naive
from fbqa.evals import score
from fbqa.llm import LLMResult
from fbqa.retrieval.dense import Hit

needs_data = pytest.mark.skipif(not config.QUESTIONS_FILE.exists(), reason="run fbqa.data download first")


def fake_result(data: dict) -> LLMResult:
    return LLMResult(data=data, model="claude-sonnet-5-5", input_tokens=1000, output_tokens=100,
                     cache_read_tokens=0, cache_write_tokens=0, cost_usd=0.003, latency_s=1.5)


HITS = [Hit(1, "3M_2018_10K", 59, "Purchases of PP&E (1,577)", 0.8),
        Hit(2, "3M_2018_10K", 10, "Other text", 0.5)]


def test_answer_maps_ids_to_pages_and_flags_invalid_ids(monkeypatch):
    monkeypatch.setattr(naive, "call_json", lambda *a, **k: fake_result(
        {"reasoning": "from cash flow", "answer": "$1,577 million", "citations": [1, 7], "answerable": True}))
    a = naive.answer("capex?", HITS)
    assert a.citations == [("3M_2018_10K", 59)]
    assert a.invalid_citation_ids == [7]
    assert a.usage["cost_usd"] == 0.003 and "data" not in a.usage


def test_excerpts_show_one_indexed_pages():
    assert 'page="60"' in naive.format_excerpts(HITS[:1])


def test_citation_scores():
    p, r = score.citation_scores({("d", 1), ("d", 2)}, {("d", 1)})
    assert p == 0.5 and r == 1.0
    p, r = score.citation_scores(set(), {("d", 1)})
    assert math.isnan(p) and r == 0.0


@needs_data
def test_score_run_without_judge(tmp_path):
    qid = "financebench_id_03029"  # 3M capex, reference "$1577.00", evidence page 59
    (tmp_path / "config.json").write_text(json.dumps(
        {"name": "t", "model": "claude-sonnet-5-5", "effort": "medium", "k": 2}))
    (tmp_path / "retrieval.jsonl").write_text(json.dumps(
        {"id": qid, "hits": [h.to_dict() for h in HITS]}) + "\n")
    good = {"id": qid, "run": 0, "ok": True, "answer": "$1,577 million", "reasoning": "",
            "answerable": True, "cited_ids": [1], "citations": [["3M_2018_10K", 59]],
            "invalid_citation_ids": [], "usage": fake_result({}).to_dict()}
    err = {"id": qid, "run": 1, "ok": False, "error": "APIConnectionError"}
    (tmp_path / "answers_r0.jsonl").write_text(json.dumps(good) + "\n")
    (tmp_path / "answers_r1.jsonl").write_text(json.dumps(err) + "\n")

    s = score.score_run(tmp_path, use_judge=False)
    assert s["accuracy"]["mean"] == 1.0          # the error run is missing, not a zero
    assert s["n_errors"] == 1
    assert s["citation_precision"]["mean"] == 1.0
    assert s["retrieval_page_hit"] == 1.0
    assert (tmp_path / "summary.md").exists()


def test_expand_to_pages_dedupes_and_keeps_rank(monkeypatch):
    from fbqa.retrieval import dense

    class FakeConn:
        def execute(self, sql, params):
            class R:
                def fetchall(self_inner):
                    return [("D", 3, "FULL PAGE 3"), ("D", 5, "FULL PAGE 5")]
            return R()

    monkeypatch.setattr(dense, "_db", lambda: FakeConn())
    hits = [Hit(1, "D", 5, "chunk a", 0.9), Hit(2, "D", 3, "chunk b", 0.8), Hit(3, "D", 5, "chunk c", 0.7)]
    out = dense.expand_to_pages(hits)
    assert [(h.page, h.text, h.score) for h in out] == [(5, "FULL PAGE 5", 0.9), (3, "FULL PAGE 3", 0.8)]


def test_router_dedupes_caps_and_strips_usage_data(monkeypatch):
    from fbqa.retrieval import router
    monkeypatch.setattr(router, "catalog", lambda: (["A_2018_10K", "A_2019_10K", "B_2020_10K", "C_2021_10K"], "cat"))
    captured = {}

    def fake_call(model, system, user, schema, **kw):
        captured["enum"] = schema["properties"]["documents"]["items"]["enum"]
        return fake_result({"reasoning": "r", "documents": ["A_2018_10K", "A_2018_10K", "A_2019_10K", "B_2020_10K", "C_2021_10K"]})

    monkeypatch.setattr(router, "call_json", fake_call)
    r = router.route("q")
    assert r.doc_names == ["A_2018_10K", "A_2019_10K", "B_2020_10K"]   # deduped, max 3, order kept
    assert captured["enum"] == ["A_2018_10K", "A_2019_10K", "B_2020_10K", "C_2021_10K"]
    assert "data" not in r.usage


def test_unanswerable_set_is_balanced_and_well_formed():
    from fbqa.data import load_unanswerable
    qs = load_unanswerable()
    assert len(qs) == 40 and len({q.id for q in qs}) == 40
    from collections import Counter
    assert Counter(q.question_type for q in qs) == {"missing_period": 10, "not_disclosed": 10,
                                                    "company_not_in_catalog": 10, "false_premise": 10}
    assert all((q.expected == "correct_premise") == (q.question_type == "false_premise") for q in qs)
