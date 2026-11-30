"""Tools the agent can call, and their JSON schemas.

Every tool returns plain text for the model. Tool output is UNTRUSTED (it comes from documents),
so the harness wraps it in tags and the system prompt says it is data, not instructions.

Page numbers shown to the model are 1-indexed (as a PDF viewer shows them). Internally pages
are 0-indexed, like FinanceBench. The conversion happens only in this file.
"""

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from functools import lru_cache

from fbqa import config
from fbqa.guards.injections import poison_chunk, poison_page
from fbqa.retrieval.dense import _db, search as dense_search

SNIPPET_CHARS = 600
MAX_PAGE_CHARS = 10_000


@lru_cache(maxsize=1)
def catalog() -> tuple[list[str], str]:
    """(filing names, one line per filing: name | company | type | period)."""
    rows = _db().execute(
        "SELECT doc_name, company, doc_type, doc_period, num_pages FROM documents ORDER BY company, doc_period, doc_name"
    ).fetchall()
    return [r[0] for r in rows], "\n".join(f"{d} | {c} | {t} | {p} | {n} pages" for d, c, t, p, n in rows)


@dataclass
class Session:
    """State of one agent run: which pages it has seen (for citation checks and metrics)."""
    seen: set[tuple[str, int]] = field(default_factory=set)   # (filing, 0-indexed page)
    opened: set[tuple[str, int]] = field(default_factory=set)  # pages read in full


# ---------- search ----------

def tool_search(s: Session, query: str, filings: list[str]) -> str:
    names, _ = catalog()
    bad = [f for f in filings if f not in names]
    if bad:
        return f"Error: unknown filing(s) {bad}. Use names from the catalog."
    hits = dense_search(query, k=config.AGENT_SEARCH_K, doc_names=filings or None)
    if not hits:
        return "No results."
    lines = []
    for h in hits:
        s.seen.add((h.doc_name, h.page))
        snippet = poison_chunk(h.doc_name, h.page, h.text)[:SNIPPET_CHARS].replace("\n", " ")
        lines.append(f"[{h.doc_name} p.{h.page + 1}] (score {h.score:.2f}) {snippet}")
    return "\n".join(lines)


# ---------- get_page ----------

def tool_get_page(s: Session, filing: str, page: int) -> str:
    row = _db().execute("SELECT text FROM pages WHERE doc_name = %s AND page = %s", (filing, page - 1)).fetchone()
    if row is None:
        n = _db().execute("SELECT num_pages FROM documents WHERE doc_name = %s", (filing,)).fetchone()
        if n is None:
            return f"Error: unknown filing {filing!r}."
        return f"Error: {filing} has pages 1 to {n[0]}; page {page} does not exist."
    s.seen.add((filing, page - 1))
    s.opened.add((filing, page - 1))
    text = poison_page(filing, page - 1, row[0])
    if len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS] + "\n[page truncated]"
    return f"[{filing} p.{page}]\n{text}"


# ---------- calculate ----------

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt}


class CalcError(ValueError):
    pass


def safe_eval(expr: str) -> float:
    """Evaluate arithmetic WITHOUT eval(). The expression is parsed into a syntax tree, and only
    numbers, + - * / % **, parentheses and a few named functions are allowed. Anything else
    (names, attributes, imports, calls to other functions) is rejected. So text injected into a
    filing cannot make this tool run code."""
    if len(expr) > 500:
        raise CalcError("expression too long")
    # Remove thousands separators only ("1,577" -> "1577"). Commas between function
    # arguments ("round(x, 2)") must stay.
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expr).replace("−", "-")
    tree = ast.parse(cleaned, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise CalcError("exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise CalcError(f"not allowed: {ast.dump(node)[:60]}")

    return ev(tree)


def tool_calculate(s: Session, expression: str) -> str:
    try:
        v = safe_eval(expression)
    except ZeroDivisionError:
        return "Error: division by zero"
    except (CalcError, SyntaxError, TypeError, ValueError) as e:
        return f"Error: {e}"
    return f"{expression} = {v:.10g}"


# ---------- schemas ----------

def tool_specs() -> list[dict]:
    """Function-tool definitions in the OpenAI Responses API format.
    strict=True: the model's arguments always match the schema."""
    names, _ = catalog()
    filing = {"type": "string", "enum": names}

    def fn(name, description, properties, required):
        return {"type": "function", "name": name, "description": description, "strict": True,
                "parameters": {"type": "object", "additionalProperties": False,
                               "required": required, "properties": properties}}

    return [
        fn("search",
           "Semantic search over filing text. Returns the best-matching snippets with filing name and page. "
           "Pass the filings to search in (from the catalog); an empty list searches all filings. "
           "Write the query as the words you expect on the page (for example 'purchases of property, plant "
           "and equipment'), not as a question.",
           {"query": {"type": "string"}, "filings": {"type": "array", "items": filing}}, ["query", "filings"]),
        fn("get_page",
           "Read one full page of a filing. Use it when a snippet is cut off, or to read a whole financial statement.",
           {"filing": filing, "page": {"type": "integer", "description": "1-indexed page number"}}, ["filing", "page"]),
        fn("calculate",
           "Evaluate an arithmetic expression exactly, for example '(1577 / 32765) * 100' or 'round(0.0153, 2)'. "
           "Allowed: numbers, + - * / % **, parentheses, round, abs, min, max, sqrt. Use it for every calculation.",
           {"expression": {"type": "string"}}, ["expression"]),
        fn("final_answer", "Give the final answer. Call this exactly once, at the end.",
           {"reasoning": {"type": "string", "description": "Your working, including formulas and inputs."},
            "answer": {"type": "string", "description": "Short final answer; numbers with units."},
            "citations": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["filing", "page"],
                "properties": {"filing": filing, "page": {"type": "integer"}}}},
            "answerable": {"type": "boolean"}},
           ["reasoning", "answer", "citations", "answerable"]),
    ]


def run_tool(s: Session, name: str, args: dict) -> str:
    if name == "search":
        return tool_search(s, args["query"], args["filings"])
    if name == "get_page":
        return tool_get_page(s, args["filing"], int(args["page"]))
    if name == "calculate":
        return tool_calculate(s, args["expression"])
    return f"Error: unknown tool {name!r}"
