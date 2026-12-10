"""Day One as a source (dayone.py) against tests/fake_dayone.py, a stand-in `dayone mcp` with made-up entries.

KB:PRIVACY made-up entries only; never starts the real Day One CLI. Each sync launches the fake (~0.5 s).
"""
import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

from mcp import Client
import pytest
from test_mcp_server import CFG, CountingEmbed, fake_embed

from journal_rag.app import dayone, mcp_server
from journal_rag.app.dayone import DayOneSource, entry_note, entry_title
from journal_rag.app.vault import Vault
from journal_rag.core import generate, search

FAKE = Path(__file__).with_name("fake_dayone.py")
TOPICS = ["squat 100 kg at the gym", "lemon pasta for dinner", "walked the market in Oaxaca", "read Piranesi",
          "fixed the bookshelf anchors"]


def make_entries(n=120):
    start = datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        when = start - timedelta(days=i)
        body = f"# Day {i}\n\nToday I {TOPICS[i % len(TOPICS)]}. Entry number {i}."
        if i == 3:
            body = "![](dayone-moment://ABCDEF0123456789ABCDEF0123456789)\nPhoto from the hike."
        if i == 4:
            body = "   "
        out.append({"id": f"{i:032X}", "body": body, "date": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "timeZone": "America/New_York", "userEditDate": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "richTextJSON": {"contents": [{"text": "run"}] * 60}, "tags": []})
    return out


@pytest.fixture
def entries_file(tmp_path):
    p = tmp_path / "entries.json"
    p.write_text(json.dumps(make_entries()))
    return p


def source(entries_file, interval=0):
    return DayOneSource(sys.executable, [str(FAKE)], min_interval_s=interval,
                        env={"FAKE_DAYONE_ENTRIES": str(entries_file)})


def edit(entries_file, fn):
    es = json.loads(entries_file.read_text())
    entries_file.write_text(json.dumps(fn(es)))


def test_entry_title_uses_local_date_and_heading():
    e = {"date": "2026-12-01T03:00:00Z", "timeZone": "America/New_York", "body": "# Hike\n\ntext"}
    assert entry_title(e) == "2026-11-30 · Hike"   # 03:00 UTC is still the 30th in New York
    assert entry_title({"date": "2026-12-01T03:00:00Z", "timeZone": "Nowhere/Bad", "body": "x"}) == "2026-12-01"
    assert entry_title({"body": ""}) == "Day One entry"


def test_markdown_escapes_are_dropped():
    note, _ = entry_note({"id": "e1", "date": "2026-12-01T12:00:00Z",
                          "body": "# Plan\\! A\n\nWe left at 5\\. Done\\! A \\*star\\*, a\\\\b, 1\\-2\\_3"})
    assert note["text"] == "# Plan! A\n\nWe left at 5. Done! A *star*, a\\b, 1-2_3"
    assert note["title"] == "2026-12-01 · Plan! A"


def test_fetch_pages_through_every_entry(entries_file):
    src = source(entries_file)
    stamps = src.scan()
    assert len(stamps) == 120 and src.last_fetch["calls"] == 3   # 50 + 50 + 20
    assert src.read(f"{4:032X}") == (None, "empty")
    note, _ = src.read(f"{3:032X}")
    assert "dayone-moment" not in note["text"] and "Photo from the hike." in note["text"]


def test_sync_reembeds_only_changed_entries(entries_file, tmp_path, tok):
    embed = CountingEmbed()
    v = Vault(source(entries_file), tmp_path / "index", dict(CFG), embed, tok)
    first = v.refresh()
    assert first["notes"] == 119 and first["unreadable"] == 1 and first["stale"] == ""
    total = embed.texts

    def change(es):
        es[10]["body"] += " Added a line later."
        del es[20]
        return es
    edit(entries_file, change)
    second = v.refresh()
    assert second["changed"] == 1 and second["removed"] == 1
    assert embed.texts - total == int((v.chunks["note_id"] == f"{10:032X}").sum())
    assert f"{20:032X}" not in set(v.chunks["note_id"])


def test_unreadable_day_one_keeps_the_index(entries_file, tmp_path, tok):
    v = Vault(source(entries_file), tmp_path / "index", dict(CFG), CountingEmbed(), tok)
    n = v.refresh()["chunks"]
    v.source.command = str(tmp_path / "no-such-dayone")
    stats = v.refresh()
    assert stats["stale"] and stats["chunks"] == n and stats["removed"] == 0


def test_min_interval_skips_refetch(entries_file, monkeypatch):
    src = source(entries_file, interval=60)
    src.scan()
    monkeypatch.setattr(src, "_fetch", lambda: pytest.fail("fetched again inside the interval"))
    assert len(src.scan()) == 120


def test_server_over_day_one(entries_file, tmp_path, tok, monkeypatch):
    monkeypatch.setattr(search, "embed_query", lambda model, q, name: fake_embed([q])[0])
    notes = mcp_server.Notes(source(entries_file), tmp_path / "index", dict(CFG), model=object(),
                             embed_docs=fake_embed, tok=tok)
    server = mcp_server.build_server(notes)

    async def go():
        async with Client(server) as c:
            hits = await c.call_tool("search_notes", {"query": "squat kg gym", "k": 3})
            top = hits.structured_content["results"][0]
            note = await c.call_tool("read_note", {"note_id": top["note_id"]})
            return top, note.structured_content, hits.structured_content["warning"]
    top, note, warn = asyncio.run(go())
    assert "squat" in top["text"] and top["title"].startswith("2026-")
    assert note["text"].startswith("# Day") and warn == ""


def test_never_calls_writing_tools():
    src = Path(dayone.__file__).read_text()
    assert "create_entry" not in src.split('"""', 2)[2] and "update_entry" not in src.split('"""', 2)[2]


def test_mentions_by_date_over_day_one(entries_file, tmp_path, tok, monkeypatch):
    monkeypatch.setattr(search, "embed_query", lambda model, q, name: fake_embed([q])[0])
    notes = mcp_server.Notes(source(entries_file), tmp_path / "index", dict(CFG), model=object(),
                             embed_docs=fake_embed, tok=tok)
    server = mcp_server.build_server(notes)
    piranesi = [e for e in make_entries() if "Piranesi" in e["body"]]   # newest first
    newest, oldest = (dayone.entry_day(piranesi[0]), dayone.entry_day(piranesi[-1]))

    async def go(args):
        async with Client(server) as c:
            return (await c.call_tool("mentions_by_date", args)).structured_content
    last = asyncio.run(go({"words": "When was the last time I read Piranesi?", "k": 3}))
    assert last["total"] == len(piranesi) and last["results"][0]["date"] == newest
    dates = [x["date"] for x in last["results"]]
    assert dates == sorted(dates, reverse=True)
    first = asyncio.run(go({"words": "Piranesi", "oldest_first": True, "k": 1}))
    assert first["results"][0]["date"] == oldest
    # every entry says "Today": only the ones holding both words are returned, though newer ones say "today"
    both = asyncio.run(go({"words": "today Piranesi", "k": 30}))
    assert both["match"] == "all words" and both["total"] == len(piranesi) and both["results"][0]["date"] == newest
    assert all(x["matched"] == ["piranesi", "today"] for x in both["results"])
    assert both["others"] == 118 - len(piranesi)   # 118 readable entries say "today" (not the photo)
    none = asyncio.run(go({"words": "zebra"}))
    assert none["match"] == "similar meaning"


def test_last_time_of_takes_every_entry_on_that_day(entries_file, tmp_path, tok, monkeypatch):
    monkeypatch.setattr(search, "embed_query", lambda model, q, name: fake_embed([q])[0])
    calls = []

    def fake_answer(question, cfg, model, chunks, vecs, prompt_question=None):
        calls.append(sorted(set(chunks["note_id"])))
        return "x [1]", [], ["p"], [], "fact", {"notes": [chunks.at[0, "note_id"]], "wall_s": 0.1}
    monkeypatch.setattr(generate, "answer_question", fake_answer)
    es = make_entries()
    newest = next(e for e in es if "Piranesi" in e["body"])
    twin = {**newest, "id": "F" * 32, "body": "# Evening\n\nFinished Piranesi tonight.",
            "date": newest["date"].replace("T14:", "T23:")}   # later the same local day
    entries_file.write_text(json.dumps(es + [twin]))
    notes = mcp_server.Notes(source(entries_file), tmp_path / "index", dict(CFG), model=object(),
                             embed_docs=fake_embed, tok=tok)

    async def go(args):
        async with Client(mcp_server.build_server(notes)) as c:
            return (await c.call_tool("ask_notes", args)).structured_content
    r = asyncio.run(go({"question": "what did I think of Piranesi the last time?", "last_time_of": "Piranesi"}))
    assert calls[-1] == sorted([newest["id"], twin["id"]])
    assert r["scope"].startswith(f"the last time: 2 notes dated {dayone.entry_day(newest)}")
