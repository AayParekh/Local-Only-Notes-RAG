"""replay.py: rated answers asked again, judged old vs new, verdicts saved (fake answer model, example notes)."""
import json

from test_chat import notes, router, vault_dir  # noqa: F401  (fixtures)

from journal_rag.app import chat, feedback
from journal_rag.evals import replay


def test_replay_judges_rated_answers(notes, router, monkeypatch, capsys):  # noqa: F811
    index_dir = notes.vault.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    rating = {"answer": "partial", "citations": "right", "reason": "incomplete", "note": "missed the rest"}
    for rid, answer in (("a1", "partial"), ("a2", "good")):
        feedback.append(index_dir, {"id": rid, "question": "What did I do on April 2?", "answer": "old",
                                    "saved_at": "2026-12-06T10:00:00", "prompt_version": "v9",
                                    "rating": {**rating, "answer": answer}})
    monkeypatch.setattr(chat, "open_notes", lambda ap, args: (notes, "m", {}))
    monkeypatch.setattr(chat, "find_index_dir", lambda ap, args: index_dir)
    monkeypatch.setattr("sys.argv", ["replay", "--dayone"])
    answers = iter(["b", ""])   # better on the partial one (asked first), skip the good one
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    replay.main()

    rows = [json.loads(x) for x in (index_dir / replay.FILE).read_text().splitlines()]
    assert [(r["id"], r["verdict"], r["new_prompt"]) for r in rows] == [("a1", "better", "v9")]
    assert rows[0]["answer"] == "100 kg for 3 [1]"
    out = capsys.readouterr().out
    assert "missed the rest" in out and "better 1" in out

    monkeypatch.setattr("builtins.input", lambda prompt: "s")
    replay.main()   # a1 is judged for v9 already: only a2 is asked
    rows = [json.loads(x) for x in (index_dir / replay.FILE).read_text().splitlines()]
    assert [r["id"] for r in rows] == ["a1", "a2"]
