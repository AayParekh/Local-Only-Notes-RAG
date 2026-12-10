"""chat.py: date rules, the routing step, and replies over the made-up example notes (no Ollama)."""
from datetime import date
import json
from types import SimpleNamespace

import pytest
from test_mcp_server import CFG, fake_embed

from journal_rag.app import chat, mcp_server
from journal_rag.app.vault import FolderSource
from journal_rag.core import generate, search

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


def route0(question, today, model):
    return chat.route(question, today, model)[0]


@pytest.fixture
def router(monkeypatch):
    """A fake router model: replies with the JSON it is given; records the prompts it saw."""
    state = {"reply": {"kind": "none", "target": ""}, "asked": [], "rewrite": None, "rewrites": []}

    class FakeClient:
        def chat(self, model, messages, format=None, **kw):
            if format == chat.REWRITE_SCHEMA:   # a follow-up being rewritten
                state["rewrites"].append(messages[-1]["content"])
                content = {"standalone": state["rewrite"] or ""}
            else:
                assert format == chat.ROUTE_SCHEMA   # the reply is forced into the schema
                state["asked"].append(messages[-1]["content"])
                content = state["reply"]
            return SimpleNamespace(message=SimpleNamespace(content=json.dumps(content)),
                                   prompt_eval_count=300, eval_count=12)
    monkeypatch.setattr(generate, "client", lambda: FakeClient())
    return state


def test_route_without_a_cue_asks_no_model(router):
    assert route0("What did I cook for Sam's dinner party?", WED, "m") == ("all",)
    assert route0("What happened on March 15?", WED, "m") == ("day", date(2026, 3, 15), 1)
    assert router["asked"] == []


def test_route_last_first_count(router):
    router["reply"] = {"kind": "last", "target": "Sam"}
    assert route0("what did we talk about the last time I saw Sam?", WED, "m") == ("last", "Sam")
    router["reply"] = {"kind": "first", "target": "Maya"}
    assert route0("when did I first meet Maya?", WED, "m") == ("first", "Maya")
    router["reply"] = {"kind": "count", "target": "climbing"}
    assert route0("how often did I go climbing?", WED, "m") == ("count", "climbing")


def test_route_keeps_the_pipeline_when_the_model_is_off(router):
    router["reply"] = {"kind": "last", "target": "Sam"}   # no "last" cue in the question: not believed
    assert route0("when did I first meet Sam?", WED, "m") == ("all",)
    router["reply"] = {"kind": "last", "target": "the"}   # no keyword left
    assert route0("the last time?", WED, "m") == ("all",)
    router["reply"] = {"kind": "none", "target": ""}
    assert route0("the last book I read", WED, "m") == ("all",)


@pytest.fixture
def notes(vault_dir, tmp_path, tok, monkeypatch):
    monkeypatch.setattr(search, "embed_query", lambda model, q, name: fake_embed([q])[0])
    seen, dated_calls = [], []

    def fake_answer(question, cfg, model, chunks, vecs, dated=False):
        seen.append(sorted(set(chunks["note_id"])))
        dated_calls.append(dated)
        return "100 kg for 3 [1]", [], ["p1"], [], "fact", {"notes": [chunks.at[0, "note_id"]], "wall_s": 0.1}
    monkeypatch.setattr(generate, "answer_question", fake_answer)
    n = mcp_server.Notes(FolderSource(vault_dir), tmp_path / "index", dict(CFG), model=object(),
                         embed_docs=fake_embed, tok=tok)
    n.seen, n.dated = seen, dated_calls
    return n


@pytest.fixture
def vault_dir(tmp_path):
    import shutil

    from test_mcp_server import EXAMPLES
    d = tmp_path / "vault"
    shutil.copytree(EXAMPLES, d)
    return d


def respond0(notes, question, model, today):
    return chat.respond(notes, question, model, today)[0]


def test_every_question_runs_the_pipeline(notes, router):
    out = respond0(notes, "What is my best squat?", "m", WED)
    assert "▸ search: all notes" in out and "\n100 kg for 3 [1]\n" in out and "sources: [1]" in out
    assert len(notes.seen) == 1 and len(notes.seen[0]) > 2


def test_reply_for_a_day_and_a_last_time(notes, router):
    out = respond0(notes, "What did I do on April 2?", "m", WED)
    assert notes.seen[-1] == ["Daily/2026-04-02.md"] and "▸ search: notes dated 2026-04-02 (Thursday)" in out
    router["reply"] = {"kind": "last", "target": "squat"}
    out = respond0(notes, "What did I lift the last time I squatted?", "m", WED)
    assert notes.seen[-1] == ["Daily/2026-04-02.md"] and "▸ search: the last time: 1 note dated 2026-04-02" in out
    out = respond0(notes, "What happened on March 20?", "m", WED)
    assert out.splitlines()[1:] == ["▸ search: notes dated 2026-03-20 (Friday)",
                                    "No notes are dated 2026-03-20. The nearest dates with notes: 2026-03-14 and 2026-04-02."]


def test_reply_for_how_often_counts_without_the_answer_model(notes, router):
    router["reply"] = {"kind": "count", "target": "squat"}
    out = respond0(notes, "How often did I squat?", "m", WED)
    lines = out.splitlines()
    assert lines[1] == "▸ count: no title holds every word of 'squat'; counting notes that mention it"
    assert lines[2].startswith("3 notes mention 'squat'") and "\n  2026-04-02\n" in out and "2026-04-02 · 2026-04-02" not in out
    assert notes.seen == []


def test_steps_and_cost(notes, router):
    router["reply"] = {"kind": "last", "target": "squat"}
    text, usage = chat.respond(notes, "What did I lift the last time I squatted?", "m", WED)
    lines = text.splitlines()
    assert lines[0].startswith("▸ route: cue word (last); m said") and lines[1].startswith("▸ search: the last time")
    assert usage["router_prompt"] == 300 and usage["router_reply"] == 12
    text, _ = chat.respond(notes, "What did I do on April 2?", "m", WED)
    assert text.splitlines()[0] == '▸ route: date rule: "april 2" -> 2026-04-02'
    s = chat.cost_summary([usage, {**usage, "prompt": 2000, "reply": 100, "seconds": 10.0}])
    assert s.startswith("2 questions: per question 1,300 prompt + 62 reply tokens (router 312)")
    assert "API cost $0" in s


def test_find_period_and_route(router):
    assert chat.find_period("what happened in 2026?", WED)[0] == (date(2026, 1, 1), 365)
    assert chat.find_period("what did I do in March", WED)[0] == (date(2026, 3, 1), 31)
    assert chat.find_period("during feb 2024", WED)[0] == (date(2024, 2, 1), 29)
    assert chat.find_period("my 2026 goals", WED)[0] is None and chat.find_period("in 2099", WED)[0] is None
    assert route0("Sam called me some time in 2026. What was the call about?", WED, "m") == \
        ("period", date(2026, 1, 1), 365)
    assert router["asked"] == []


def test_when_lists_the_dates_from_the_index(notes, router):
    router["reply"] = {"kind": "when", "target": "squat"}
    text, _ = chat.respond(notes, "When did I squat?", "m", WED)
    assert notes.seen[-1] == ["Daily/2026-04-02.md", "Fitness/Gym log.md", "Fitness/Running.md"]
    assert "Notes that name 'squat':\n  2026-04-02\n  undated · Gym log" in text   # the date once
    assert notes.dated[-1] is True   # a when question: passages labelled with their dates


def test_passages_are_dated_when_notes_are_picked(notes, router):
    respond0(notes, "What is my best squat?", "m", WED)
    assert notes.dated[-1] is False   # all notes: the locked prompt, unchanged
    respond0(notes, "What did I do on April 2?", "m", WED)
    assert notes.dated[-1] is True
    router["reply"] = {"kind": "last", "target": "squat"}
    respond0(notes, "What did I lift the last time I squatted?", "m", WED)
    assert notes.dated[-1] is True


def test_dated_title():
    assert chat.dated_title("2026-04-02", "2026-04-02 Long run") == "2026-04-02 Long run"
    assert chat.dated_title("2026-04-02", "Long run") == "2026-04-02 · Long run"
    assert chat.dated_title("", "Gym log") == "undated · Gym log"


def test_second_look_after_not_found(notes, router, monkeypatch):
    calls = []

    def answer(question, cfg, model, chunks, vecs, dated=False):
        ids = sorted(set(chunks["note_id"]))
        calls.append(ids)
        text = "NOT FOUND" if len(ids) > 4 else "found it [1, 2]"
        return text, [], ["p"], [], "fact", {"notes": list(chunks["note_id"][:3]), "wall_s": 0.1,
                                              "prompt_tokens": 100, "reply_tokens": 5}
    monkeypatch.setattr(generate, "answer_question", answer)
    r = chat.reply(notes, "What is my best squat?", "m", WED)
    assert len(calls) == 2 and len(calls[1]) <= 4 and r["answer"] == "found it [1, 2]"
    assert any(x.startswith("search: second look after NOT FOUND") for x in r["steps"])
    assert [x[:3] for x in r["sources"]] == ["[1]", "[2]"]   # "[1, 2]" cites both; the 3rd passage is not listed
    assert r["usage"]["prompt"] == 200


def test_a_period_also_searches_undated_notes(notes, router):
    text, _ = chat.respond(notes, "Which books did I read in 2025?", "m", WED)
    assert "▸ search: notes dated 2025-01-01 to 2025-12-31, and undated notes" in text
    assert "Reading/Books 2025.md" in notes.seen[-1] and "Daily/2026-04-02.md" not in notes.seen[-1]


def test_follow_up_is_rewritten_to_stand_alone(notes, router):
    history = [{"q": "What did I do on April 2?", "a": "You squatted 100 kg for 3 [1]."}]
    router["rewrite"] = "How much did I squat on April 2?"
    r = chat.reply(notes, "how much was that?", "m", WED, history=history)
    assert r["steps"][0] == 'follow-up: rewritten as "How much did I squat on April 2?"'
    assert r["steps"][1] == 'route: date rule: "april 2" -> 2026-04-02' and r["question"].startswith("How much")
    assert "Question: What did I do on April 2?" in router["rewrites"][-1]
    assert r["usage"]["router_prompt"] == 300 and notes.seen[-1] == ["Daily/2026-04-02.md"]
    router["rewrite"] = ""   # an empty rewrite keeps the question
    assert chat.reply(notes, "What is my best squat?", "m", WED, history=history)["steps"][0] == \
        "follow-up: stands on its own, kept"


def test_no_history_no_rewrite_call(notes, router):
    r = chat.reply(notes, "What is my best squat?", "m", WED, history=[{"q": " ", "a": "x"}, "junk"])
    assert router["rewrites"] == [] and r["steps"][0].startswith("route:")
    assert chat.clean_history([{"q": "a" * 2000, "a": "b"}] * 5) == [{"q": "a" * 800, "a": "b"}] * 3


def test_memory_carries_the_searched_dates(notes, router):
    r = chat.reply(notes, "What did I do on April 2?", "m", WED)
    assert r["memory"].startswith("100 kg for 3 [1]")
    assert "(searched: notes dated 2026-04-02 (Thursday))" in r["memory"] and "(sources: [1] 2026-04-02)" in r["memory"]


def test_count_by_title_first(notes, router):
    # two notes mention Oaxaca; one is titled for the trip: "how many trips" counts that one
    router["reply"] = {"kind": "count", "target": "trips to Oaxaca"}
    r = chat.reply(notes, "How many trips did I take to Oaxaca?", "m", WED)
    assert r["steps"][1] == "count: 1 note title holds every word of 'trips to Oaxaca'"
    assert r["answer"].startswith("1 note is titled with 'trips to Oaxaca':\n  undated · Oaxaca trip")
    assert notes.titled("Oaxaca") == [("Travel/Oaxaca trip.md", "", "Oaxaca trip")] and notes.titled("the") == []


def test_did_and_dates_combine(router):
    router["reply"] = {"kind": "did", "target": "Priya"}
    assert route0("Did I hang out with Priya in November?", WED, "m") == ("did", "Priya", (date(2026, 11, 1), 30))
    router["reply"] = {"kind": "count", "target": "dates with Sam"}
    assert route0("How many dates with Sam in 2026?", WED, "m") == ("count", "dates with Sam", (date(2026, 1, 1), 365))
    asked = len(router["asked"])
    assert route0("What happened last Tuesday?", WED, "m") == ("day", date(2026, 12, 8), 1)   # a date: no model
    assert len(router["asked"]) == asked
    router["reply"] = {"kind": "none", "target": ""}   # a cue, but nothing usable: the date decides
    assert route0("Did I write anything in November?", WED, "m") == ("period", date(2026, 11, 1), 30)


@pytest.fixture
def title_only(notes, vault_dir, monkeypatch):
    (vault_dir / "Daily" / "2026-11-14.md").write_text("# Coffee with Tom, Lunch with Priya\n")
    calls = []

    def answer(question, cfg, model, chunks, vecs, dated=False):   # strict, like the locked prompt with a bare title
        calls.append(sorted(set(chunks["note_id"])))
        return "NOT FOUND", [], ["p"], [], "fact", {"notes": [chunks.at[0, "note_id"]], "wall_s": 0.1}
    monkeypatch.setattr(generate, "answer_question", answer)
    notes.calls = calls
    return notes


def test_did_lists_the_notes_naming_it(title_only, router):
    router["reply"] = {"kind": "did", "target": "Priya"}
    r = chat.reply(title_only, "Did I hang out with Priya in November?", "m", WED)
    assert title_only.calls[-1] == ["Daily/2026-11-14.md"]
    assert r["answer"].startswith("The passages do not say it in so many words")
    assert r["answer"].endswith("Notes dated 2026-11-01 to 2026-11-30 that name 'Priya':\n"
                                "  2026-11-14 · Coffee with Tom, Lunch with Priya")
    r = chat.reply(title_only, "Did I see Priya in October?", "m", WED)
    assert r["answer"] == ("No note dated 2026-10-01 to 2026-10-31 names 'Priya', and searching the notes dated "
                           "2026-10-01 to 2026-10-31 by meaning found nothing.\n\nNotes that name it at other "
                           "times (newest 1):\n  2026-11-14 · Coffee with Tom, Lunch with Priya")
    router["reply"] = {"kind": "did", "target": "Lisbon"}
    runs = len(title_only.calls)
    r = chat.reply(title_only, "Have I ever been to Lisbon?", "m", WED)
    assert len(title_only.calls) == runs + 1 and len(title_only.calls[-1]) > 2   # all notes searched by meaning
    assert r["answer"] == "No note names 'Lisbon', and searching all notes by meaning found nothing."


def test_did_falls_back_to_meaning(notes, router, monkeypatch):
    calls = []

    def answer(question, cfg, model, chunks, vecs, dated=False):
        calls.append(sorted(set(chunks["note_id"])))
        return "an answer [1]", [], ["p"], [], "fact", {"notes": [chunks.at[0, "note_id"]], "wall_s": 0.1}
    monkeypatch.setattr(generate, "answer_question", answer)
    router["reply"] = {"kind": "did", "target": "Lisbon"}
    r = chat.reply(notes, "Have I ever been to Lisbon?", "m", WED)
    assert len(calls[-1]) > 2 and r["answer"] == "an answer [1]"
    assert any("searching all notes by meaning" in s for s in r["steps"])
