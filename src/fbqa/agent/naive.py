"""Week-1 baseline: retrieve once, answer once, cite excerpt ids.

This is not yet an agent (no tool loop). It is the floor every later change must beat.
"""

from dataclasses import asdict, dataclass, field

from fbqa import config
from fbqa.llm import call_json
from fbqa.retrieval.dense import Hit

SYSTEM = """You answer questions about company financial filings: 10-K, 10-Q, 8-K and earnings releases.

Use only the numbered excerpts in the user message. Do not use outside knowledge.

Rules:
- Put the short final answer in "answer". For a number, give the number with its unit, for example "$1,577 million" or "24.3%".
- Put your working in "reasoning". When you calculate, show the formula and the inputs.
- In "citations", list the id of every excerpt you used. Cite only excerpts that support the answer.
- If the excerpts do not contain enough information, set "answerable" to false, and say in "answer" what is missing. Do not guess."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
        "answerable": {"type": "boolean"},
    },
    "required": ["reasoning", "answer", "citations", "answerable"],
    "additionalProperties": False,
}


def format_excerpts(hits: list[Hit]) -> str:
    # Page numbers are shown 1-indexed, as a PDF viewer shows them. Citations use ids,
    # so the model never has to convert page numbers, and an invented id is easy to detect.
    parts = [
        f'<excerpt id="{i}" doc="{h.doc_name}" page="{h.page + 1}">\n{h.text}\n</excerpt>'
        for i, h in enumerate(hits, 1)
    ]
    return "<excerpts>\n" + "\n".join(parts) + "\n</excerpts>"


@dataclass
class Answer:
    answer: str
    reasoning: str
    answerable: bool
    cited_ids: list[int]
    citations: list[tuple[str, int]]  # (doc_name, 0-indexed page) for valid ids
    invalid_citation_ids: list[int]
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def answer(question: str, hits: list[Hit], model: str = config.ANSWER_MODEL,
           effort: str = config.ANSWER_EFFORT) -> Answer:
    user = f"{format_excerpts(hits)}\n\nQuestion: {question}"
    res = call_json(model, SYSTEM, user, SCHEMA, effort=effort)
    d = res.data
    ids = [int(i) for i in d.get("citations", [])]
    valid = [i for i in ids if 1 <= i <= len(hits)]
    usage = res.to_dict()
    usage.pop("data")
    return Answer(
        answer=d["answer"],
        reasoning=d["reasoning"],
        answerable=bool(d["answerable"]),
        cited_ids=ids,
        citations=sorted({(hits[i - 1].doc_name, hits[i - 1].page) for i in valid}),
        invalid_citation_ids=[i for i in ids if i not in valid],
        usage=usage,
    )
