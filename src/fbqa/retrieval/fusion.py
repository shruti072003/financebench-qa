"""Reciprocal rank fusion (RRF): merge several ranked lists into one.

Each list gives a chunk the score 1 / (C + rank), and the scores are added.
- Only ranks are used, never raw scores. A cosine similarity (0..1) and a ts_rank_cd value
  (unbounded) are on different scales, so adding them directly would be meaningless.
- A chunk ranked well by both lists beats a chunk ranked first by only one.
- C (usually 60) flattens the curve: rank 1 vs rank 2 matters less than "in the list" vs "not".
"""

from fbqa.retrieval.dense import Hit


def rrf(ranked_lists: list[list[Hit]], c: int = 60) -> list[Hit]:
    scores: dict[int, float] = {}
    first_seen: dict[int, Hit] = {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits, 1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (c + rank)
            first_seen.setdefault(h.chunk_id, h)
    order = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [Hit(cid, first_seen[cid].doc_name, first_seen[cid].page, first_seen[cid].text, scores[cid])
            for cid in order]
