from fbqa.retrieval.bm25 import BM25


def make():
    texts = [
        "capital expenditures purchases of property plant and equipment million",
        "medium term note million usd million fixed rate million",
        "dividends paid to shareholders million",
        "revenue million",
    ]
    return BM25([1, 2, 3, 4], ["A", "A", "B", "B"], [0, 1, 0, 1], texts)


def test_rare_word_beats_common_word():
    # "million" is in every chunk, so it carries almost no weight; "capital" decides.
    hits = make().search("capital expenditure million", k=2)
    assert hits[0].chunk_id == 1


def test_doc_filter():
    hits = make().search("million dividends", k=4, doc_names=["B"])
    assert {h.doc_name for h in hits} == {"B"} and hits[0].chunk_id == 3


def test_no_matching_words_returns_nothing():
    assert make().search("zebra", k=3) == []
