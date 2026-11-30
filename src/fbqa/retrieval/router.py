"""Query routing: pick the filings a question is about, before searching.

Vector search compares meaning only. "3M capital expenditure FY2018" is close in meaning to
"Boeing capital expenditure FY2022", so search over all filings mixes companies and years.
A router reads the question and a catalog of filings (company, type, period) and picks the
few filings to search. Then search runs only inside them.

The catalog holds the filings in the database. A production system would hold every filing
of every company, which makes routing harder; here it is the 84 FinanceBench filings.
"""

from dataclasses import asdict, dataclass, field
from functools import lru_cache

from fbqa import config
from fbqa.llm import call_json
from fbqa.retrieval.dense import _db

MAX_DOCS = 3

SYSTEM = """You route questions about company financial filings to the filings that can answer them.

You get a catalog of filings, one per line: doc_name | company | type | period.
Pick the filings that most likely contain the answer:
- Match the company named in the question. A company can be named in different ways ("Coca Cola" = "Coca-Cola", "Square" = "Block").
- Match the fiscal year or quarter. An annual question (for example "FY2022") goes to the 10-K for that year. A quarterly question ("Q2 of FY2024") goes to that 10-Q or earnings release.
- If a question compares several years, pick the filing for the latest year first; it usually reports the earlier years too.
- Pick 1 filing when one is clearly right, and at most 3."""


@dataclass
class Route:
    doc_names: list[str]
    reasoning: str
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def catalog() -> tuple[list[str], str]:
    rows = _db().execute(
        "SELECT doc_name, company, doc_type, doc_period FROM documents ORDER BY company, doc_period, doc_name"
    ).fetchall()
    names = [r[0] for r in rows]
    text = "\n".join(f"{d} | {c} | {t} | {p}" for d, c, t, p in rows)
    return names, text


def route(question: str, model: str = config.ROUTER_MODEL, effort: str = "low") -> Route:
    names, text = catalog()
    schema = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            # enum: the model can only return filings that exist.
            "documents": {"type": "array", "items": {"type": "string", "enum": names}},
        },
        "required": ["reasoning", "documents"],
        "additionalProperties": False,
    }
    user = f"<catalog>\n{text}\n</catalog>\n\nQuestion: {question}"
    res = call_json(model, SYSTEM, user, schema, effort=effort, max_tokens=4000, schema_name="route")
    docs = list(dict.fromkeys(res.data["documents"]))[:MAX_DOCS]  # dedupe, keep order
    usage = res.to_dict()
    usage.pop("data")
    return Route(docs, res.data["reasoning"], usage)
