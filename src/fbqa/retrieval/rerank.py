"""Cross-encoder reranking with BAAI/bge-reranker-v2-m3 (runs locally).

An embedding model (bi-encoder) turns the question and each chunk into vectors SEPARATELY,
then compares the vectors. That is fast (chunk vectors are computed once, at indexing), but
the model never sees the question and the chunk together.

A cross-encoder reads the question and one chunk TOGETHER, as one input, and outputs one
relevance score. Every word of the question can attend to every word of the chunk, so it
judges relevance much better. It is too slow to run on 50,000 chunks per question, so it
only re-scores a short list of candidates that fast search already found.
"""

from functools import lru_cache

import torch
from sentence_transformers import CrossEncoder

from fbqa import config
from fbqa.retrieval.dense import Hit


@lru_cache(maxsize=1)
def model() -> CrossEncoder:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return CrossEncoder(config.RERANK_MODEL, device=device, max_length=512)


def rerank(query: str, hits: list[Hit], top_n: int) -> list[Hit]:
    if not hits:
        return []
    scores = model().predict([(query, h.text) for h in hits], batch_size=16, show_progress_bar=False)
    order = sorted(range(len(hits)), key=lambda i: float(scores[i]), reverse=True)[:top_n]
    return [Hit(hits[i].chunk_id, hits[i].doc_name, hits[i].page, hits[i].text, float(scores[i])) for i in order]
