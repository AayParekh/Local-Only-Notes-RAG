"""Gold-context mode: the gold notes replace retrieval (generate.gold_passages, answer_question(gold_ids=...))."""
import numpy as np
import pandas as pd
import pytest

from journal_rag.core import generate
from journal_rag.core.generate import (
    answer_question,
    gold_passages,
    SYSTEM_LIST,
    SYSTEM_V1,
)


def notes(n_long=6, tokens=900):
    """A long note (n_long chunks of `tokens` each, one shared paragraph between neighbours), a short note, and vectors
    that put the long note's chunk 4 nearest the query [1, 0]."""
    long_texts = [f"L{i}\n\nL{i + 1}" for i in range(n_long)]
    rows = [(f"raw/long.md#{i}", "raw/long.md", t, tokens) for i, t in enumerate(long_texts)]
    rows += [("raw/short.md#0", "raw/short.md", "S0 see [x](https://ex.com/a)", 50)]
    chunks = pd.DataFrame(rows, columns=["chunk_id", "note_id", "text", "n_tokens"]).assign(title="T")
    vecs = np.array([[0.0, 1.0]] * len(chunks))
    vecs[min(4, n_long - 1)] = [1.0, 0.0]
    return chunks, vecs


QVEC = np.array([1.0, 0.0])


def test_short_note_is_sent_whole():
    chunks, vecs = notes()
    passages, ids, cut = gold_passages(chunks, vecs, QVEC, ["raw/short.md"])
    assert passages == ["S0 see [x](https://ex.com/a)"] and ids == ["raw/short.md"] and not cut


def test_long_note_is_a_window_around_the_best_chunk():
    chunks, vecs = notes()
    passages, _, cut = gold_passages(chunks, vecs, QVEC, ["raw/long.md"])
    # cap 2,000 tokens = chunk 4 plus one 900-token neighbour (after first)
    assert cut
    assert passages == ["L4\n\nL5\n\nL6"]


def test_total_budget_is_split_across_gold_notes():
    chunks, vecs = notes(n_long=2, tokens=1500)
    _, _, cut_one = gold_passages(chunks, vecs, QVEC, ["raw/long.md"])
    assert cut_one   # 2 x 1,500 > the 2,000 per-note cap
    chunks, vecs = notes(n_long=2, tokens=900)
    _, _, cut_alone = gold_passages(chunks, vecs, QVEC, ["raw/long.md"])
    _, _, cut_shared = gold_passages(chunks, vecs, QVEC, ["raw/long.md", "raw/short.md", "raw/short.md"])
    assert not cut_alone   # 1,800 fits 2,000
    assert cut_shared      # 5,000 // 3 = 1,666 < 1,800


def test_unknown_gold_note_is_an_error():
    chunks, vecs = notes()
    with pytest.raises(ValueError):
        gold_passages(chunks, vecs, QVEC, ["raw/missing.md"])


@pytest.fixture
def fake_ollama(monkeypatch):
    """No Ollama: record the prompt sent, route every question as `label`, fail if search is called."""
    sent = {}

    class Client:
        def chat(self, model, messages, options, think, **kw):
            sent["system"], sent["prompt"] = messages[0]["content"], messages[1]["content"]
            return {"message": {"content": "NOT FOUND"}, "done_reason": "stop"}

    def no_search(*a, **k):
        raise AssertionError("gold-context mode must not search")

    monkeypatch.setattr(generate, "check_local", lambda m: None)
    monkeypatch.setattr(generate, "client", lambda: Client())
    monkeypatch.setattr(generate, "search", no_search)
    monkeypatch.setattr(generate, "embed_query", lambda model, q, name: QVEC)

    def route_as(label):
        monkeypatch.setattr(generate.router, "route", lambda client, model, q, state: label)
    return sent, route_as


@pytest.mark.parametrize("label, system", [("fact", SYSTEM_V1), ("list", SYSTEM_LIST)])
def test_answer_question_sends_gold_notes_with_the_routes_prompt(fake_ollama, label, system):
    sent, route_as = fake_ollama
    route_as(label)
    chunks, vecs = notes()
    cfg = {"prompt_version": "v9", "llm_model": "fake", "embed_model": "fake"}
    text, hits, passages, problems, got_label, stats = answer_question(
        "q?", cfg, None, chunks, vecs, gold_ids=["raw/long.md", "raw/short.md"])
    assert hits == [] and got_label == label and sent["system"] == system
    assert passages == ["L4\n\nL5\n\nL6", "S0 see x"]   # v9 cleans links in gold passages too
    assert "[2] S0 see x" in sent["prompt"]
    assert stats["gold_cut"] is True and problems == []
