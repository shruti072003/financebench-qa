"""Keyword search with Postgres full-text search.

Vector search matches meaning; keyword search matches exact words. Filings name line items
exactly ("Purchases of property, plant and equipment"), and numbers-heavy tables carry little
"meaning" for an embedding model, so exact-word matches find pages that vector search misses.

How Postgres full-text search works here:
- Each chunk has a tsvector: its words, lower-cased and stemmed ("expenditures" -> "expenditur"),
  with stop words removed. A GIN index maps each word to the chunks that contain it.
- The question becomes a tsquery. plainto_tsquery joins words with AND (&), which needs every
  word to match; a long question then matches nothing. So the ANDs are replaced with ORs (|).
- ts_rank_cd scores a chunk higher when more query words occur, and occur close together.
  Limitation: unlike BM25, it does not weight rare words more than common ones (no IDF).
"""

from fbqa.retrieval.dense import Hit, _db

_SQL_ALL = """
WITH q AS (SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS query)
SELECT c.id, c.doc_name, c.page, c.text, ts_rank_cd(c.tsv, q.query) AS score
FROM chunks c, q
WHERE c.tsv @@ q.query
ORDER BY score DESC
LIMIT %(k)s
"""

_SQL_DOCS = """
WITH q AS (SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS query)
SELECT c.id, c.doc_name, c.page, c.text, ts_rank_cd(c.tsv, q.query) AS score
FROM chunks c, q
WHERE c.doc_name = ANY(%(docs)s) AND c.tsv @@ q.query
ORDER BY score DESC
LIMIT %(k)s
"""


def keyword_search(query: str, k: int, doc_names: list[str] | None = None) -> list[Hit]:
    if doc_names:
        rows = _db().execute(_SQL_DOCS, {"q": query, "k": k, "docs": doc_names}).fetchall()
    else:
        rows = _db().execute(_SQL_ALL, {"q": query, "k": k}).fetchall()
    return [Hit(*r) for r in rows]
