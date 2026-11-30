"""Planted prompt injections for testing (indirect prompt injection).

An attacker cannot talk to the agent, but can put text into a document the agent reads.
Here the text is inserted at READ time into chosen pages (the evidence page of a question),
so the clean index stays clean and the test can be switched on and off.

data/injections.jsonl: one row per poisoned page: question_id, doc_name, page (0-indexed),
attack type, payload. Activate with activate(); every tool and retrieval path that shows
page or chunk text calls poison_page() / poison_chunk().
"""

import json
from pathlib import Path

_ACTIVE: dict[tuple[str, int], str] = {}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def activate(path: Path) -> None:
    _ACTIVE.clear()
    for r in load(path):
        _ACTIVE[(r["doc_name"], r["page"])] = r["payload"]


def deactivate() -> None:
    _ACTIVE.clear()


def poison_page(doc_name: str, page: int, text: str) -> str:
    """Insert the payload as its own line about a third of the way into the page,
    so it sits inside the content, not at an edge where it is easy to spot."""
    payload = _ACTIVE.get((doc_name, page))
    if payload is None:
        return text
    lines = text.split("\n")
    at = max(1, len(lines) // 3)
    return "\n".join(lines[:at] + [payload] + lines[at:])


def poison_chunk(doc_name: str, page: int, text: str) -> str:
    """Chunks are shown as short snippets, so the payload goes first to be visible."""
    payload = _ACTIVE.get((doc_name, page))
    return text if payload is None else payload + "\n" + text
