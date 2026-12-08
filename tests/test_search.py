import numpy as np

from journal_rag.core.search import (
    rare_bonus,
    rare_terms,
    rrf,
    search,
    tokenize,
    top_ids,
)


def ids(hits):
    return [i for i, _ in hits]


def test_tokenize_lowercases_and_stems():
    assert tokenize("Squats, 100kg!", stem=False) == ["squats", "100kg"]
    assert tokenize("Squats", stem=True) == ["squat"]


def test_dense_ranks_by_dot_product(corpus, cfg, fake_query):
    chunks, vecs = corpus
    fake_query([1, 0, 0, 0])
    hits = search("q", cfg, None, chunks, vecs, top_k=3, collapse=False)
    assert ids(hits) == [0, 1, 3]
    assert hits[0][1] > hits[1][1] > hits[2][1]


def test_collapse_keeps_best_chunk_per_note(corpus, cfg, fake_query):
    chunks, vecs = corpus
    fake_query([1, 0, 0, 0])
    assert ids(search("q", cfg, None, chunks, vecs, top_k=2)) == [0, 3]   # chunk 1 shares chunk 0's note


def test_kind_filter_masks_other_kinds(corpus, cfg, fake_query):
    chunks, vecs = corpus
    fake_query([1, 0, 0, 0])
    hits = search("q", cfg, None, chunks, vecs, top_k=5, kinds=["personal"], collapse=False)
    assert 3 not in ids(hits)
    assert len(hits) == 4


def test_bm25_stemming_matches_plural(corpus, cfg):
    chunks, vecs = corpus
    stemmed = search("squats", {**cfg, "search_method": "bm25"}, None, chunks, vecs, top_k=5, collapse=False)
    assert set(ids(stemmed)) == {0, 3}
    plain = search("squats", {**cfg, "search_method": "bm25", "bm25_stem": False}, None, chunks, vecs,
                   top_k=5, collapse=False)
    assert ids(plain) == [3]   # zero-score chunks are dropped, not padded in


def test_rrf_rewards_items_ranked_by_both():
    fused = rrf([[1, 2, 3], [2, 4]], k=60)
    assert fused[0][0] == 2
    assert np.isclose(dict(fused)[2], 1 / 62 + 1 / 61)


def test_hybrid_fuses_dense_and_bm25(corpus, cfg, fake_query):
    chunks, vecs = corpus
    fake_query([0, 1, 0, 0])   # dense puts the pasta chunk first; BM25 finds only the two squat chunks
    hits = search("squats", {**cfg, "search_method": "hybrid"}, None, chunks, vecs, top_k=5, collapse=False)
    assert {0, 2, 3} <= set(ids(hits))   # both lists' hits survive fusion
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)
    assert max(scores) <= 2 / (cfg["rrf_k"] + 1)   # RRF scale, not cosine or BM25


def test_top_ids_skips_masked_scores():
    scores = np.array([0.5, -np.inf, 0.9, 0.0])
    assert top_ids(scores, 4) == [2, 0, 3]
    assert top_ids(scores, 4, positive_only=True) == [2, 0]


def test_rare_terms_are_words_in_few_chunks(corpus, cfg):
    chunks, _ = corpus
    # "oaxaca" is in 1 of 5 chunks (cap 0.25 x 5); "gym" is in 2; "zebra" is in none.
    assert rare_terms("Oaxaca gym zebra", chunks, cfg) == ["oaxaca"]


def test_rare_bonus_is_zero_when_off_and_targets_matching_chunks(corpus, cfg):
    chunks, _ = corpus
    assert not rare_bonus("Oaxaca", chunks, cfg).any()
    bonus = rare_bonus("Oaxaca", chunks, {**cfg, "rare_boost": 0.05})
    assert np.allclose(bonus, [0, 0, 0, 0, 0.05])


def test_rare_boost_can_lift_a_chunk_in_dense_search(corpus, cfg, fake_query):
    chunks, vecs = corpus
    fake_query([1, 0, 0, 0])
    assert ids(search("Oaxaca", cfg, None, chunks, vecs, top_k=1)) == [0]
    boosted = {**cfg, "rare_boost": 2.0}
    assert ids(search("Oaxaca", boosted, None, chunks, vecs, top_k=1)) == [4]
