"""Local embedding model. It runs on the Mac GPU (MPS) when available, so indexing costs nothing."""

import threading
from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from fbqa import config


@lru_cache(maxsize=1)
def model() -> SentenceTransformer:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(config.EMBED_MODEL, device=device)


def embed_passages(texts: list[str], batch_size: int = 64) -> np.ndarray:
    # normalize_embeddings=True makes every vector length 1, so cosine similarity = dot product.
    return model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)


_lock = threading.Lock()  # the web API calls this from several threads; one encode at a time


def embed_query(text: str) -> np.ndarray:
    with _lock:
        return model().encode(config.EMBED_QUERY_PREFIX + text, normalize_embeddings=True, show_progress_bar=False)
