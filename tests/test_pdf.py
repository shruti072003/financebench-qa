from fbqa.ingest.pdf import clean_page_text, split_text


def test_clean_page_text_drops_blank_lines_nul_and_extra_spaces():
    raw = "Net income \n \n$\n5,363 \x00\n\n   Total   assets  "
    assert clean_page_text(raw) == "Net income\n$\n5,363\nTotal assets"


def test_short_text_is_one_chunk():
    assert split_text("hello world", size=100, overlap=10) == ["hello world"]


def test_empty_text_gives_no_chunks():
    assert split_text("", size=100, overlap=10) == []


def test_chunks_respect_size_and_cover_all_words():
    words = [f"w{i}" for i in range(500)]
    text = " ".join(words)
    chunks = split_text(text, size=200, overlap=40)
    assert all(len(c) <= 200 for c in chunks)
    seen = set(" ".join(chunks).split())
    assert seen == set(words)  # nothing lost
    assert all(not c.startswith(" ") for c in chunks)


def test_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(300))
    a, b = split_text(text, size=200, overlap=50)[:2]
    assert set(a.split()) & set(b.split())  # neighbours share words


def test_no_word_is_cut_in_half():
    text = " ".join(["abcdefghij"] * 100)
    for c in split_text(text, size=95, overlap=20):
        assert all(w == "abcdefghij" for w in c.split())
