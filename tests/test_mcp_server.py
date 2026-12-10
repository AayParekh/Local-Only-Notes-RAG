"""The MCP server and its vault index (vault.py, mcp_server.py), on a copy of examples/notes with fake models.

KB:PRIVACY made-up notes only; no embedder, tokenizer download or Ollama (answer_question is replaced).
"""
import asyncio
import os
from pathlib import Path
import shutil
import zlib

from mcp import Client
import numpy as np
import pytest

from journal_rag.app import mcp_server
from journal_rag.app.vault import FolderSource, Vault
from journal_rag.core import generate, search

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "notes"
DIM = 256
CFG = {"embed_model": "fake", "chunk_tokens": 60, "overlap_tokens": 10, "header_on": True,
       "search_method": "dense", "k_candidates": 50, "bm25_stem": True, "rrf_k": 60, "k_final": 10,
       "rare_boost": 0, "rare_max_df": 0.01, "rerank_on": False, "llm_model": "fake-llm", "prompt_version": "v9"}


def fake_embed(texts):
    """Bag of stemmed words hashed into DIM dimensions, unit length: shared words make vectors close."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, t in enumerate(texts):
        for w in search.tokenize(t, stem=True):
            out[row, zlib.crc32(w.encode()) % DIM] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


class CountingEmbed:
    def __init__(self):
        self.texts = 0

    def __call__(self, texts):
        self.texts += len(texts)
        return fake_embed(texts)


@pytest.fixture
def vault_dir(tmp_path):
    d = tmp_path / "vault"
    shutil.copytree(EXAMPLES, d)
    return d


@pytest.fixture
def fake_query(monkeypatch):
    monkeypatch.setattr(search, "embed_query", lambda model, q, name: fake_embed([q])[0])


def make_vault(vault_dir, tmp_path, tok, embed=None, cfg=CFG):
    return Vault(FolderSource(vault_dir), tmp_path / "index", dict(cfg), embed or CountingEmbed(), tok)


# ---- vault ---------------------------------------------------------------------------------------------------

def test_index_ids_are_vault_relative_and_skip_hidden_attachments_empty(vault_dir, tmp_path, tok):
    v = make_vault(vault_dir, tmp_path, tok)
    stats = v.refresh()
    ids = set(v.chunks["note_id"])
    assert "Fitness/Gym log.md" in ids                      # no "raw/" prefix (§10 item 1)
    assert not any(i.startswith((".obsidian", "Attachments")) for i in ids)
    assert v.rejects == {"Daily/Empty.md": "empty"}
    assert stats["notes"] == 11 and stats["unreadable"] == 1
    assert len(v.vecs) == len(v.chunks) and list(v.chunks.index) == list(range(len(v.chunks)))
    assert set(v.chunks.loc[v.chunks["note_id"] == "Reading/Highlights - Thinking in Systems.md", "kind"]) == {"quotes"}


def test_refresh_embeds_only_changed_notes(vault_dir, tmp_path, tok):
    embed = CountingEmbed()
    v = make_vault(vault_dir, tmp_path, tok, embed)
    v.refresh()
    total = embed.texts
    assert v.refresh()["embedded"] == 0 and embed.texts == total   # nothing changed

    note = vault_dir / "Food" / "Recipes.md"
    note.write_text(note.read_text() + "\n## Flatbread\n\nFlour, yoghurt, salt. Hot pan, two minutes a side.\n")
    os.utime(note, ns=(1, 1))   # a distinct stamp even on a coarse clock
    stats = v.refresh()
    n_recipe_chunks = int((v.chunks["note_id"] == "Food/Recipes.md").sum())
    assert stats["changed"] == 1 and stats["embedded"] == n_recipe_chunks == embed.texts - total
    assert len(v.vecs) == len(v.chunks)

    (vault_dir / "Food" / "Restaurants.md").unlink()
    stats = v.refresh()
    assert stats["removed"] == 1 and "Food/Restaurants.md" not in set(v.chunks["note_id"])


def test_saved_index_reloads_without_embedding(vault_dir, tmp_path, tok):
    make_vault(vault_dir, tmp_path, tok).refresh()
    embed = CountingEmbed()
    again = make_vault(vault_dir, tmp_path, tok, embed)
    assert again.refresh()["changed"] == 0 and embed.texts == 0
    assert len(again.chunks) > 0


def test_settings_change_rebuilds(vault_dir, tmp_path, tok):
    make_vault(vault_dir, tmp_path, tok).refresh()
    embed = CountingEmbed()
    other = make_vault(vault_dir, tmp_path, tok, embed, cfg={**CFG, "chunk_tokens": 80})
    assert other.refresh()["changed"] == 11 + 1 and embed.texts == len(other.chunks)


def test_note_text_only_reads_indexed_notes(vault_dir, tmp_path, tok):
    (tmp_path / "secret.md").write_text("outside the vault")
    v = make_vault(vault_dir, tmp_path, tok)
    v.refresh()
    assert v.note_text("Fitness/Gym log.md") == (vault_dir / "Fitness" / "Gym log.md").read_text()
    for bad in ("../secret.md", "/etc/hosts", ".obsidian/README.md", "Daily/Empty.md", "nope.md"):
        assert v.note_text(bad) is None


# ---- server --------------------------------------------------------------------------------------------------

@pytest.fixture
def server(vault_dir, tmp_path, tok, fake_query):
    notes = mcp_server.Notes(FolderSource(vault_dir), tmp_path / "index", dict(CFG), model=object(), embed_docs=fake_embed, tok=tok)
    return mcp_server.build_server(notes)


def call(server, tool, args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(tool, args)
    return asyncio.run(go())


def test_tools_listed_read_only(server):
    async def go():
        async with Client(server) as c:
            return (await c.list_tools()).tools
    tools = {t.name: t for t in asyncio.run(go())}
    assert set(tools) == {"search_notes", "mentions_by_date", "read_note", "ask_notes"}
    assert all(t.annotations.read_only_hint for t in tools.values())


def test_tools_can_be_limited(vault_dir, tmp_path, tok, fake_query):
    notes = mcp_server.Notes(FolderSource(vault_dir), tmp_path / "index", dict(CFG), model=object(),
                             embed_docs=fake_embed, tok=tok)
    async def go():
        async with Client(mcp_server.build_server(notes, mcp_server.CHAT_TOOLS)) as c:
            return {t.name for t in (await c.list_tools()).tools}
    assert asyncio.run(go()) == {"ask_notes", "mentions_by_date"}


def test_search_notes_ranks_the_right_note(server):
    r = call(server, "search_notes", {"query": "back squat kg", "k": 3})
    assert not r.is_error
    results = r.structured_content["results"]
    assert len(results) == 3 and results[0]["note_id"] == "Fitness/Gym log.md"
    assert [x["rank"] for x in results] == [1, 2, 3]


def test_read_note_and_unknown_id(server):
    r = call(server, "read_note", {"note_id": "Projects/Bookshelf.md"})
    assert r.structured_content["title"] == "Bookshelf project"
    assert "60 mm wall anchors" in r.structured_content["text"]
    bad = call(server, "read_note", {"note_id": "../../etc/passwd"})
    assert bad.is_error and "no indexed note" in bad.content[0].text


def test_ask_notes_maps_citations_to_notes(server, monkeypatch):
    def fake_answer(question, cfg, model, chunks, vecs, prompt_question=None):
        notes = ["Fitness/Gym log.md", "Daily/2026-04-02.md"]
        return '100 kg for 3 [1] "100 kg for 3 reps"', [], ["p1", "p2"], [], "fact", {"notes": notes, "wall_s": 1.0}
    monkeypatch.setattr(generate, "answer_question", fake_answer)
    r = call(server, "ask_notes", {"question": "What is my best squat?"}).structured_content
    assert r["citation_check"] == "passed"
    assert r["sources"][0] == {"passage": 1, "note_id": "Fitness/Gym log.md", "title": "Gym log", "cited": True}
    assert r["sources"][1]["cited"] is False
    assert "passages" not in r   # passage text is for the local web page and chat only


def test_ask_notes_reports_refused_model(server, monkeypatch):
    def refuse(*a, **k):
        raise SystemExit("'x:cloud' looks like a cloud model")
    monkeypatch.setattr(generate, "answer_question", refuse)
    r = call(server, "ask_notes", {"question": "anything"})
    assert r.is_error and "refused" in r.content[0].text   # an error result, not a dead server


def test_folder_dates_come_from_the_file_name(vault_dir, tmp_path, tok):
    v = make_vault(vault_dir, tmp_path, tok)
    v.refresh()
    dates = dict(zip(v.chunks["note_id"], v.chunks["date"]))
    assert dates["Daily/2026-04-02.md"] == "2026-04-02" and dates["Fitness/Gym log.md"] == ""


def test_mentions_by_date_puts_dated_mentions_first(server):
    r = call(server, "mentions_by_date", {"words": "when did I last squat?"}).structured_content
    assert r["match"] == "all words" and r["total"] == 3   # the daily note, the gym log, the running note ("squats")
    first = r["results"][0]
    assert first["note_id"] == "Daily/2026-04-02.md" and first["date"] == "2026-04-02"
    assert first["matched"] == ["squat"]
    assert [x["date"] for x in r["results"][1:]] == ["", ""]   # undated notes come last


def test_near_name():
    assert mcp_server.near_name("sam", "samantha") and mcp_server.near_name("samantha", "sam")
    assert mcp_server.near_name("priya", "pryia") and mcp_server.near_name("christopher", "kristopher")
    assert not mcp_server.near_name("tom", "tim")      # too short for a typo
    assert not mcp_server.near_name("al", "alex")      # too short for a prefix
    assert not mcp_server.near_name("maya", "mara")
    assert mcp_server.edit_distance("priya", "pryia") == 1 and mcp_server.edit_distance("abc", "") == 3


def test_mentions_match_names_spelt_another_way(vault_dir, tmp_path, tok, fake_query):
    # made-up names: a nickname, a typo, and a common word ("same") that must not count as a name
    (vault_dir / "Daily" / "2026-05-01.md").write_text("# Lunch\nLunch with Katarina. We ordered the same thing.\n")
    (vault_dir / "Daily" / "2026-05-09.md").write_text("# Walk\nA long walk with Pryia by the river.\n")
    (vault_dir / "Daily" / "2026-05-10.md").write_text("# Same again\nSame route as before, alone.\n")
    notes = mcp_server.Notes(FolderSource(vault_dir), tmp_path / "index", dict(CFG), model=object(),
                             embed_docs=fake_embed, tok=tok)
    server = mcp_server.build_server(notes)
    r = call(server, "mentions_by_date", {"words": "Kat"}).structured_content
    names = notes._name_words()
    assert "katarina" in names and "pryia" in names and "same" not in names   # "same" is also written lowercase
    assert r["match"] == "all words" and [x["note_id"] for x in r["results"]] == ["Daily/2026-05-01.md"]
    assert r["results"][0]["matched"] == ["katarina (for kat)"]
    r = call(server, "mentions_by_date", {"words": "Priya"}).structured_content
    assert [x["note_id"] for x in r["results"]] == ["Daily/2026-05-09.md"]
    # an exact match exists: no spelling matches are added
    (vault_dir / "Daily" / "2026-05-20.md").write_text("# Call\nCalled Kat.\n")
    r = call(server, "mentions_by_date", {"words": "Kat"}).structured_content
    assert [x["note_id"] for x in r["results"]] == ["Daily/2026-05-20.md"] and r["results"][0]["matched"] == ["kat"]


def test_parse_day():
    from datetime import date
    today = date(2026, 12, 6)
    for text in ["2026-03-15", "Sunday, March 15th", "march 15", "Mar 15", "15 March", "3/15", "March 15, 2026"]:
        assert mcp_server.parse_day(text, today) == date(2026, 3, 15), text
    assert mcp_server.parse_day("December 25", today) == date(2025, 12, 25)   # no year: the most recent one
    assert mcp_server.parse_day("Feb 29", today) == date(2024, 2, 29)
    with pytest.raises(ValueError):
        mcp_server.parse_day("last Tuesday", today)


def test_relative_span():
    from datetime import date
    wed = date(2026, 12, 9)   # a Wednesday
    d = lambda m, dd: date(2026, m, dd)   # noqa: E731
    cases = {"today": (d(12, 9), 1), "Yesterday": (d(12, 8), 1), "3 days ago": (d(12, 6), 1),
             "this past week": (d(12, 3), 7), "the past week?": (d(12, 3), 7), "past 3 days": (d(12, 7), 3),
             "the past few days": (d(12, 7), 3), "this week": (d(12, 7), 3), "last week": (d(11, 30), 7),
             "2 weeks ago": (d(11, 23), 7), "last weekend": (d(12, 5), 2), "Tuesday": (d(12, 8), 1),
             "on Tuesday": (d(12, 8), 1), "last Wednesday": (d(12, 2), 1), "wednesday": (d(12, 9), 1),
             "this month": (d(12, 1), 9), "last month": (d(11, 1), 30), "past month": (d(11, 10), 30)}
    for text, want in cases.items():
        assert mcp_server.relative_span(text, wed) == want, text
    sun = date(2026, 12, 6)
    assert mcp_server.relative_span("this weekend", sun) == (d(12, 5), 2)
    assert mcp_server.relative_span("last weekend", sun) == (d(11, 28), 2)
    assert mcp_server.relative_span("Sam's birthday", wed) is None


def test_parse_span():
    from datetime import date
    wed = date(2026, 12, 9)
    assert mcp_server.parse_span("March 15", wed) == (date(2026, 3, 15), 1)
    assert mcp_server.parse_span("June 2", wed, 7) == (date(2026, 6, 2), 7)
    assert mcp_server.parse_span("this past week", wed, 1) == (date(2026, 12, 3), 7)   # sets its own length
    with pytest.raises(ValueError):
        mcp_server.parse_span("Sam's birthday party", wed)


def test_ask_notes_description_has_today(server):
    from datetime import date
    async def go():
        async with Client(server) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    assert f"Today is {date.today().strftime('%A')}, {date.today().isoformat()}" in asyncio.run(go())["ask_notes"].description


@pytest.fixture
def seen(monkeypatch):
    """Replaces the answer model; records which notes each ask_notes call searched."""
    calls = []

    def fake_answer(question, cfg, model, chunks, vecs, prompt_question=None):
        assert len(chunks) == len(vecs) and list(chunks.index) == list(range(len(chunks)))
        calls.append(sorted(set(chunks["note_id"])))
        nid = chunks.at[0, "note_id"]
        return "an answer [1]", [], ["p1"], [], "fact", {"notes": [nid], "wall_s": 0.1}
    monkeypatch.setattr(generate, "answer_question", fake_answer)
    return calls


def test_ask_notes_scopes(server, seen):
    r = call(server, "ask_notes", {"question": "anything"}).structured_content
    assert r["scope"] == "all notes" and len(seen[-1]) > 2
    r = call(server, "ask_notes", {"question": "what happened?", "day": "April 2nd 2026"}).structured_content
    assert seen[-1] == ["Daily/2026-04-02.md"] and r["scope"] == "notes dated 2026-04-02 (Thursday)"
    assert r["sources"][0]["note_id"] == "Daily/2026-04-02.md"
    r = call(server, "ask_notes", {"question": "what happened?", "day": "2026-03-14", "days": 30}).structured_content
    assert seen[-1] == ["Daily/2026-03-14.md", "Daily/2026-04-02.md"] and "2026-03-14 to 2026-04-12" in r["scope"]
    r = call(server, "ask_notes", {"question": "what did I lift the last time I squatted?", "last_time_of": "squat"})
    assert seen[-1] == ["Daily/2026-04-02.md"]
    assert r.structured_content["scope"].startswith("the last time: 1 note dated 2026-04-02 mentioning 'squat'")
    r = call(server, "ask_notes", {"question": "the first time I squatted?", "first_time_of": "squats"})
    assert seen[-1] == ["Daily/2026-04-02.md"]   # the only dated note that mentions squats; undated ones come last
    # no note holds the word: all notes are searched by meaning, and the scope says it is not by date
    r = call(server, "ask_notes", {"question": "?", "last_time_of": "zebra"}).structured_content
    assert len(seen[-1]) > 2 and r["answer"] == "an answer [1]"
    assert r["scope"] == "all notes (none mentions 'zebra' word for word, so not the last time by date)"


def test_ask_notes_day_names_the_date_to_the_answer_model(server, monkeypatch):
    # passages carry no dates: without the date in the answer prompt, "last Thursday" over that day's notes was NOT FOUND
    asked = []

    def fake_answer(question, cfg, model, chunks, vecs, prompt_question=None):
        asked.append((question, prompt_question))
        return "an answer [1]", [], ["p1"], [], "fact", {"notes": [chunks.at[0, "note_id"]], "wall_s": 0.1}
    monkeypatch.setattr(generate, "answer_question", fake_answer)
    call(server, "ask_notes", {"question": "what happened last Thursday?", "day": "2026-04-02"})
    question, prompt_question = asked[-1]
    assert question == "what happened last Thursday?"   # search and the router get the question as asked
    assert prompt_question.startswith("what happened last Thursday?\n")
    assert "dated Thursday 2026-04-02, the date this question is about" in prompt_question
    call(server, "ask_notes", {"question": "what happened?", "day": "2026-03-14", "days": 30})
    assert "dated 2026-03-14 to 2026-04-12, the date" in asked[-1][1]
    call(server, "ask_notes", {"question": "anything"})
    assert asked[-1] == ("anything", None)   # no date: the prompt keeps the question as asked


def test_ask_notes_day_without_notes_answers_without_the_model(server, seen):
    r = call(server, "ask_notes", {"question": "what happened?", "day": "2026-03-20"}).structured_content
    assert seen == [] and r["answer"] == "No notes are dated 2026-03-20. The nearest dates with notes: 2026-03-14 and 2026-04-02."
    # an event passed as a day: searched over all notes instead of failing
    r = call(server, "ask_notes", {"question": "what happened at the party?", "day": "Sam's birthday"})
    assert not r.is_error and r.structured_content["scope"].startswith("all notes (") and len(seen[-1]) > 2


def test_subset_search_caches_are_dropped(vault_dir, tmp_path, tok):
    v = make_vault(vault_dir, tmp_path, tok)
    v.refresh()
    sub = v.chunks[v.chunks["note_id"] == "Daily/2026-04-02.md"].reset_index(drop=True)
    search.chunk_tokens_df(sub)
    search.get_bm25(sub, True)
    mcp_server.forget_search_caches(sub)
    assert id(sub) not in search._rare_cache and (id(sub), True) not in search._bm25_cache


def test_mentions_by_date_needs_a_keyword(server):
    r = call(server, "mentions_by_date", {"words": "when did I last see"})
    assert r.is_error and "keyword" in r.content[0].text


def test_server_starts_without_loading_torch():
    # KB:GOTCHA oterm (pydantic-ai) drops an MCP server that takes over 5 s to start; torch alone takes ~3 s.
    import subprocess
    import sys
    code = ("import sys, journal_rag.app.mcp_server, journal_rag.app.dayone; "
            "print(sorted(m for m in ('torch', 'transformers', 'sentence_transformers') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
