import math

from fbqa.retrieval.dense import Hit
from fbqa.retrieval.fusion import rrf


def H(cid):
    return Hit(cid, "D", cid, f"t{cid}", 0.0)


def test_chunk_in_both_lists_beats_chunk_first_in_one():
    dense = [H(1), H(2), H(3)]
    keyword = [H(9), H(3), H(8)]
    out = [h.chunk_id for h in rrf([dense, keyword])]
    assert out[0] == 3                 # rank 3 + rank 2 beats a single rank 1
    assert set(out) == {1, 2, 3, 8, 9}


def test_rrf_score_formula():
    out = rrf([[H(1)], [H(2), H(1)]], c=60)
    s = {h.chunk_id: h.score for h in out}
    assert math.isclose(s[1], 1 / 61 + 1 / 62)
    assert math.isclose(s[2], 1 / 61)


def test_empty_lists():
    assert rrf([[], []]) == []
