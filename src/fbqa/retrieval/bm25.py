"""BM25 keyword search, built in memory over all chunks (a few seconds at startup).

BM25 scores a chunk for a query by adding, for each query word found in the chunk:

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_len / avg_len))

- idf (inverse document frequency) = log(1 + (N - df + 0.5) / (df + 0.5)), where df is the
  number of chunks that contain the word. A word in every chunk ("million", "3m" inside 3M's
  filings) gets almost no weight; a rare word ("expenditures", "dividend") gets a lot.
  Postgres ts_rank_cd has no idf, which is why it ranked debt tables first for a capex question.
- tf is how often the word occurs in the chunk. The k1 term saturates it: the 10th occurrence
  adds much less than the 1st.
- b normalises for length, so a long chunk does not win only because it has more words.
k1 = 1.5 and b = 0.75 are the common defaults.
"""

import math
from functools import lru_cache

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from fbqa.retrieval.dense import Hit, _db

K1, B = 1.5, 0.75


class BM25:
    def __init__(self, ids, doc_names, pages, texts):
        self.ids = np.asarray(ids)
        self.doc_names = np.asarray(doc_names)
        self.pages = np.asarray(pages)
        self.texts = texts
        # Words = runs of letters/digits, lower-cased, English stop words removed.
        self.vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=True, stop_words="english")
        tf = self.vec.fit_transform(texts).tocsc().astype(np.float32)  # chunks x vocabulary
        n = tf.shape[0]
        df = np.diff(tf.indptr)                                         # chunks containing each word
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        norm = K1 * (1 - B + B * lengths / lengths.mean())
        tf = tf.tocsr()
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        data = tf.data
        tf.data = idf[tf.indices] * data * (K1 + 1) / (data + norm[rows])
        self.w = tf.tocsc()                                              # precomputed BM25 weights

    def search(self, query: str, k: int, doc_names: list[str] | None = None) -> list[Hit]:
        terms = self.vec.transform([query]).indices
        if len(terms) == 0:
            return []
        scores = np.asarray(self.w[:, terms].sum(axis=1)).ravel()
        if doc_names:
            scores = np.where(np.isin(self.doc_names, doc_names), scores, 0.0)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(int(self.ids[i]), str(self.doc_names[i]), int(self.pages[i]), self.texts[i], float(scores[i]))
                for i in top if scores[i] > 0]


@lru_cache(maxsize=1)
def index() -> BM25:
    rows = _db().execute("SELECT id, doc_name, page, text FROM chunks ORDER BY id").fetchall()
    ids, docs, pages, texts = zip(*rows)
    return BM25(ids, docs, pages, list(texts))


def bm25_search(query: str, k: int, doc_names: list[str] | None = None) -> list[Hit]:
    return index().search(query, k, doc_names)
