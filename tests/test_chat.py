"""chat.py: date rules, the routing step, and replies over the made-up example notes (no Ollama)."""
from datetime import date
import json
from types import SimpleNamespace

import pytest
from test_mcp_server import CFG, fake_embed

from journal_rag import chat, generate, mcp_server, search
from journal_rag.vault import FolderSource

WED = date(2026, 12, 9)   # a Wednesday


def test_find_day():
    d = lambda m, dd: date(2026, m, dd)   # noqa: E731
    cases = {"What happened on March 15?": (d(3, 15), 1), "what did I do on Sunday, March 15th?": (d(3, 15), 1),
             "What did I write on 2026-02-03?": (d(2, 3), 1), "What did I do the week of June 2?": (d(6, 2), 7),
             "what happened on 3/15": (d(3, 15), 1), "the 4th of July": (d(7, 4), 1), "on Dec 1st": (d(12, 1), 1),
             "What happened this past week?": (d(12, 3), 7), "what did I do yesterday": (d(12, 8), 1),
             "anything last Friday?": (d(12, 4), 1), "how was work on monday?": (d(12, 7), 1),
             "what happened in the past 2 weeks?": (d(11, 26), 14), "what did I do over the weekend?": (d(12, 5), 2),
             "What happened last month?": (d(11, 1), 30), "the past few days": (d(12, 7), 3)}
    for q, want in cases.items():
        assert chat.find_day(q, WED) == want, q
    for q in ["What did I cook for Sam's dinner party?", "the last time I saw Sam", "what did I eat last summer?",
              "my first climbing session", "24/7 support"]:
        assert chat.find_day(q, WED) is None, q


@pytest.fixture
def router(monkeypatch):
    """A fake router model: replies with the JSON it is given; records the prompts it saw."""
    state = {"reply": {"kind": "none", "target": ""}, "asked": []}

    class FakeClient:
        def chat(self, model, messages, format=None, **kw):
            assert format == chat.ROUTE_SCHEMA   # the reply is forced into the schema
            state["asked"].append(messages[-1]["content"])
            return SimpleNamespace(message=SimpleNamespace(content=json.dumps(state["reply"])))
    monkeypatch.setattr(generate, "client", lambda: FakeClient())
    return state


def test_route_without_a_cue_asks_no_model(router):
    assert chat.route("What did I cook for Sam's dinner party?", WED, "m") == ("all",)
    assert chat.route("What happened on March 15?", WED, "m") == ("day", date(2026, 3, 15), 1)
    assert router["asked"] == []


def test_route_last_first_count(router):
    router["reply"] = {"kind": "last", "target": "Sam"}
    assert chat.route("what did we talk about the last time I saw Sam?", WED, "m") == ("last", "Sam")
    router["reply"] = {"kind": "first", "target": "Maya"}
    assert chat.route("when did I first meet Maya?", WED, "m") == ("first", "Maya")
    router["reply"] = {"kind": "count", "target": "climbing"}
    assert chat.route("how often did I go climbing?", WED, "m") == ("count", "climbing")


def test_route_keeps_the_pipeline_when_the_model_is_off(router):
    router["reply"] = {"kind": "last", "target": "Sam"}   # no "last" cue in the question: not believed
    assert chat.route("when did I first meet Sam?", WED, "m") == ("all",)
    router["reply"] = {"kind": "last", "target": "the"}   # no keyword left
    assert chat.route("the last time?", WED, "m") == ("all",)
    router["reply"] = {"kind": "none", "target": ""}
    assert chat.route("the last book I read", WED, "m") == ("all",)


@pytest.fixture
def notes(vault_dir, tmp_path, tok, monkeypatch):
    monkeypatch.setattr(search, "embed_query", lambda model, q, name: fake_embed([q])[0])
    seen = []

    def fake_answer(question, cfg, model, chunks, vecs):
        seen.append(sorted(set(chunks["note_id"])))
        return "100 kg for 3 [1]", [], ["p1"], [], "fact", {"notes": [chunks.at[0, "note_id"]], "wall_s": 0.1}
    monkeypatch.setattr(generate, "answer_question", fake_answer)
    n = mcp_server.Notes(FolderSource(vault_dir), tmp_path / "index", dict(CFG), model=object(),
                         embed_docs=fake_embed, tok=tok)
    n.seen = seen
    return n


@pytest.fixture
def vault_dir(tmp_path):
    import shutil

    from test_mcp_server import EXAMPLES
    d = tmp_path / "vault"
    shutil.copytree(EXAMPLES, d)
    return d


def test_every_question_runs_the_pipeline(notes, router):
    out = chat.respond(notes, "What is my best squat?", "m", WED)
    assert out.startswith("100 kg for 3 [1]") and "searched: all notes" in out and "sources: [1]" in out
    assert len(notes.seen) == 1 and len(notes.seen[0]) > 2


def test_reply_for_a_day_and_a_last_time(notes, router):
    out = chat.respond(notes, "What did I do on April 2?", "m", WED)
    assert notes.seen[-1] == ["Daily/2026-04-02.md"] and "searched: notes dated 2026-04-02 (Thursday)" in out
    router["reply"] = {"kind": "last", "target": "squat"}
    out = chat.respond(notes, "What did I lift the last time I squatted?", "m", WED)
    assert notes.seen[-1] == ["Daily/2026-04-02.md"] and "searched: the last time: 1 note dated 2026-04-02" in out
    out = chat.respond(notes, "What happened on March 20?", "m", WED)
    assert out == "No notes are dated 2026-03-20. The nearest dates with notes: 2026-03-14 and 2026-04-02.\n" \
                  "  searched: notes dated 2026-03-20 (Friday)"


def test_reply_for_how_often_counts_without_the_answer_model(notes, router):
    router["reply"] = {"kind": "count", "target": "squat"}
    out = chat.respond(notes, "How often did I squat?", "m", WED)
    assert out.startswith("3 notes mention 'squat'") and "2026-04-02" in out and notes.seen == []
