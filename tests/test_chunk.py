from conftest import n_words

from journal_rag.core.chunk import pack, shrink, split_to_units


def test_short_piece_is_kept_whole(tok):
    assert shrink("one two three", 5, n_words, tok) == ["one two three"]


def test_long_piece_splits_on_lines_first(tok):
    piece = "a b c d\ne f g h"
    assert shrink(piece, 5, n_words, tok) == ["a b c d", "e f g h"]


def test_long_line_falls_back_to_sentences(tok):
    piece = "One two three. Four five six! Seven eight?"
    assert shrink(piece, 4, n_words, tok) == ["One two three.", "Four five six!", "Seven eight?"]


def test_unsplittable_piece_is_cut_by_tokens(tok):
    piece = "w1 w2 w3 w4 w5 w6 w7"
    assert shrink(piece, 3, n_words, tok) == ["w1 w2 w3", "w4 w5 w6", "w7"]


def test_split_to_units_respects_paragraphs_and_limit(tok):
    text = "First para.\n\n\nSecond para has more words than the limit allows here.\n  \nThird."
    units = split_to_units(text, 4, n_words, tok)
    assert units[0] == "First para."
    assert units[-1] == "Third."
    assert all(n_words(u) <= 4 for u in units)


def test_pack_budget_and_overlap():
    units = ["a b c", "d e", "f g h", "i"]
    # budget 5, overlap 2: "d e" (2 tokens) carries into the second chunk; "f g h" (3) is too big to carry.
    assert pack(units, 5, 2, n_words) == [["a b c", "d e"], ["d e", "f g h"], ["i"]]


def test_pack_never_exceeds_budget_and_keeps_order():
    units = [" ".join(["w"] * n) for n in (3, 1, 4, 2, 2, 5, 1, 3)]
    chunks = pack(units, 6, 2, n_words)
    assert all(sum(n_words(u) for u in c) <= 6 for c in chunks)
    # Dropping the overlap from each chunk gives back every unit, once, in order.
    rebuilt = list(chunks[0])
    for prev, cur in zip(chunks, chunks[1:]):
        k = max(k for k in range(len(cur) + 1) if cur[:k] == prev[len(prev) - k:])
        rebuilt += cur[k:]
    assert rebuilt == units


def test_pack_zero_overlap_partitions_units():
    units = ["a b", "c d", "e f"]
    assert pack(units, 4, 0, n_words) == [["a b", "c d"], ["e f"]]
