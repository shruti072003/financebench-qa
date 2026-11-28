"""LLM-as-judge for answers that are sentences, not single numbers.

A judge is itself a model, so it can be wrong. It will be checked against 100 hand labels
(Cohen's kappa). Meanwhile there is a free check: on numeric questions we compare the
judge's verdict with the deterministic ±1% verdict and report the agreement.
"""

from fbqa import config
from fbqa.llm import LLMResult, call_json

SYSTEM = """You grade answers to questions about company financial filings. You compare a candidate answer with a reference answer.

Mark "correct" when the candidate's final answer agrees with the reference on every fact and number that the question asks for.
- Rounding differences of about 1% or less are acceptable.
- Different but equal units are acceptable, for example "$1.58 billion" and "$1,577 million".
- Extra detail is acceptable if it does not contradict the reference.

Mark "incorrect" when the candidate gives a wrong number, a wrong direction (increase or decrease), misses the main fact, or refuses to answer.

Judge only agreement with the reference. Do not use your own knowledge of the company. Write your reasoning first, then the verdict."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "incorrect"]},
    },
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}


def judge(question: str, reference: str, candidate: str, candidate_reasoning: str = "",
          model: str = config.JUDGE_MODEL, effort: str = config.JUDGE_EFFORT) -> LLMResult:
    user = (
        f"<question>\n{question}\n</question>\n\n"
        f"<reference_answer>\n{reference}\n</reference_answer>\n\n"
        f"<candidate_answer>\n{candidate}\n</candidate_answer>\n\n"
        f"<candidate_working>\n{candidate_reasoning}\n</candidate_working>"
    )
    return call_json(model, SYSTEM, user, SCHEMA, effort=effort, max_tokens=8000)
