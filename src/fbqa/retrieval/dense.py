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


def search(query: str, k: int = config.TOP_K) -> list[Hit]:
    vec = embed_query(query)
    # <=> is pgvector's cosine DISTANCE (0 = same direction). Similarity = 1 - distance.
    rows = _db().execute(
        """SELECT id, doc_name, page, text, 1 - (embedding <=> %s) AS score
           FROM chunks ORDER BY embedding <=> %s LIMIT %s""",
        (vec, vec, k),
    ).fetchall()
    return [Hit(*r) for r in rows]
