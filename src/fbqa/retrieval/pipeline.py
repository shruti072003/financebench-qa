"""One retrieval entry point that combines the pieces, so the eval can switch them on and off.

    mode=dense         vector search only
    mode=pgfts         Postgres full-text search only (no idf)
    mode=bm25          BM25 keyword search only
    mode=hybrid_pgfts  dense + Postgres full-text, merged with reciprocal rank fusion
    mode=hybrid        dense + BM25, merged with reciprocal rank fusion
    rerank=True        a cross-encoder re-scores the top `candidates` and keeps the best k
"""

from fbqa.retrieval.dense import Hit, search
from fbqa.retrieval.fusion import rrf

MODES = ["dense", "pgfts", "bm25", "hybrid_pgfts", "hybrid"]


def _keyword(name: str):
    if name == "pgfts":
        from fbqa.retrieval.keyword import keyword_search
        return keyword_search
    from fbqa.retrieval.bm25 import bm25_search
    return bm25_search


def retrieve(query: str, k: int, doc_names: list[str] | None = None, mode: str = "dense",
             rerank: bool = False, candidates: int = 50) -> list[Hit]:
    n = candidates if rerank or mode.startswith("hybrid") else k
    if mode == "dense":
        hits = search(query, k=n, doc_names=doc_names)
    elif mode in ("pgfts", "bm25"):
        hits = _keyword(mode)(query, n, doc_names)
    elif mode in ("hybrid", "hybrid_pgfts"):
        kw = _keyword("pgfts" if mode == "hybrid_pgfts" else "bm25")
        hits = rrf([search(query, k=n, doc_names=doc_names), kw(query, n, doc_names)])
    else:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    if rerank:
        from fbqa.retrieval.rerank import rerank as do_rerank
        return do_rerank(query, hits[:candidates], top_n=k)
    return hits[:k]
