"""Baseline retrieval: vector search only, over ALL documents (a "shared store").

The question names a company and a year, but this baseline ignores that on purpose.
So it can return pages from the wrong company. The next step measures how much a metadata
filter and keyword search fix that.
"""

from dataclasses import asdict, dataclass

from fbqa import config, db
from fbqa.retrieval.embed import embed_query


@dataclass
class Hit:
    chunk_id: int
    doc_name: str
    page: int  # 0-indexed
    text: str
    score: float  # cosine similarity, higher is closer

    def to_dict(self) -> dict:
        return asdict(self)


_conn = None


def _db():
    global _conn
    if _conn is None:
        _conn = db.connect()
    return _conn


def search(query: str, k: int = config.TOP_K, doc_names: list[str] | None = None) -> list[Hit]:
    """Top-k chunks by cosine similarity, optionally only inside `doc_names`."""
    vec = embed_query(query)
    if not doc_names:
        # <=> is pgvector's cosine DISTANCE (0 = same direction). Similarity = 1 - distance.
        # This uses the HNSW index: approximate, but fast over all 50k chunks.
        rows = _db().execute(
            """SELECT id, doc_name, page, text, 1 - (embedding <=> %s) AS score
               FROM chunks ORDER BY embedding <=> %s LIMIT %s""",
            (vec, vec, k),
        ).fetchall()
    else:
        # Filtered search is EXACT on purpose. An HNSW scan finds its nearest candidates
        # first and filters after, so a selective filter can return fewer than k rows.
        # MATERIALIZED makes Postgres filter first; a few thousand rows scan in milliseconds.
        rows = _db().execute(
            """WITH c AS MATERIALIZED (
                   SELECT id, doc_name, page, text, embedding FROM chunks WHERE doc_name = ANY(%s))
               SELECT id, doc_name, page, text, 1 - (embedding <=> %s) AS score
               FROM c ORDER BY embedding <=> %s LIMIT %s""",
            (doc_names, vec, vec, k),
        ).fetchall()
    return [Hit(*r) for r in rows]


def expand_to_pages(hits: list[Hit]) -> list[Hit]:
    """Small-to-big: replace each chunk with the full page it came from.

    Small chunks are good for search (one topic each, so their vectors are precise).
    Whole pages are good for answering (a financial statement is one table, and the
    needed line can be in a different chunk from the one search found).
    Pages keep the rank of their best chunk; a page found twice appears once.
    """
    seen: dict[tuple[str, int], Hit] = {}
    for h in hits:
        seen.setdefault((h.doc_name, h.page), h)
    if not seen:
        return []
    keys = list(seen)
    rows = _db().execute(
        "SELECT doc_name, page, text FROM pages WHERE (doc_name, page) IN (SELECT * FROM unnest(%s::text[], %s::int[]))",
        ([d for d, _ in keys], [p for _, p in keys]),
    ).fetchall()
    from fbqa.guards.injections import poison_page  # no-op unless an injection test is active
    text = {(d, p): poison_page(d, p, t) for d, p, t in rows}
    return [Hit(h.chunk_id, h.doc_name, h.page, text.get(k, h.text), h.score) for k, h in seen.items()]
