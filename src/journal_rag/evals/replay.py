"""replay.py - ask the questions you rated on the web page again, with another prompt version, and judge old vs new.

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.replay --dayone --prompt-version v10
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.replay --dayone --prompt-version v10 --only partial,wrong --limit 10

For each rated answer (partial and wrong first, then good ones, which catch padding): the question, the answer you
rated with your rating and note, then the new answer with its citation check. You type b (better), s (same), w
(worse), Enter to skip, or q to stop. Each question is asked as it was answered (a follow-up as its rewrite) and with
"today" set to the day you rated it, so "yesterday" means the same day.

Verdicts go to <index dir>/feedback_replay.jsonl (private: it holds the new answer); the end prints counts, overall
and by your earlier rating. Questions already judged for this prompt version are skipped (--again to redo them).

Privacy: prints question and answer text to this terminal, for you to read; nothing is sent anywhere.
"""
import argparse
from collections import Counter
from datetime import date, datetime
import json
import os
from pathlib import Path

from journal_rag.app import chat, feedback

FILE = "feedback_replay.jsonl"
ORDER = {"wrong": 0, "partial": 1, "": 2, "good": 3}
VERDICTS = {"b": "better", "s": "same", "w": "worse"}


def judged(index_dir, version):
    path = Path(index_dir) / FILE
    if not path.exists():
        return set()
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["id"] for r in rows if r["new_prompt"] == version}


def save(index_dir, row):
    fd = os.open(Path(index_dir) / FILE, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def show(label, r, rating=None):
    kind = (r.get("trace") or {}).get("label")
    print(f"--- {label}" + (f", answered as a {kind} question" if kind else ""))
    print(r["answer"])
    for p in r.get("passages") or []:
        if p["cited"]:
            print(f"    [{p['n']}] {p['title']}")
    for f in r.get("flags", []):
        print(f"    ! {f}")
    if rating:
        print(f"    (you rated: answer {rating['answer'] or '-'}, citations {rating['citations'] or '-'}"
              + (f", {feedback.REASONS[rating['reason']]}" if rating["reason"] else "")
              + (f"; note: {rating['note']}" if rating["note"] else "") + ")")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    chat.add_source_args(ap)
    ap.add_argument("--only", help="answer ratings to replay, comma-separated (good,partial,wrong); default all")
    ap.add_argument("--limit", type=int, help="at most this many questions")
    ap.add_argument("--again", action="store_true", help="also replay questions already judged for this version")
    args = ap.parse_args()
    index_dir = chat.find_index_dir(ap, args)
    records = list(feedback.latest(index_dir).values())
    if not records:
        raise SystemExit(f"no ratings yet in {index_dir / feedback.FILE}; rate some answers on the web page first.")
    notes, router, _ = chat.open_notes(ap, args)
    version = notes.cfg["prompt_version"]
    only = set(args.only.split(",")) if args.only else None
    done = set() if args.again else judged(index_dir, version)
    todo = [r for r in records if (only is None or r["rating"]["answer"] in only) and r["id"] not in done]
    todo.sort(key=lambda r: ORDER.get(r["rating"]["answer"], 2))
    todo = todo[:args.limit] if args.limit else todo
    print(f"{len(todo)} questions to replay with prompt {version} ({len(done)} already judged for it)\n")

    verdicts = Counter()
    for i, r in enumerate(todo, 1):
        print(f"=== {i}/{len(todo)}  {r['question']}")
        show(f"rated answer (prompt {r.get('prompt_version') or '?'})", r, r["rating"])
        asked_on = date.fromisoformat(r["saved_at"][:10])
        new = chat.reply(notes, r["question"], router, today=asked_on)
        show(f"new answer (prompt {version})", new)
        answer = ""
        while answer not in ("b", "s", "w", "q", "skip"):
            answer = input("better / same / worse? [b/s/w, Enter skips, q stops] ").strip().lower() or "skip"
        print()
        if answer == "q":
            break
        if answer == "skip":
            continue
        verdict = VERDICTS[answer]
        verdicts[(r["rating"]["answer"] or "unrated", verdict)] += 1
        save(index_dir, {"id": r["id"], "saved_at": datetime.now().isoformat(timespec="seconds"),
                         "old_prompt": r.get("prompt_version", ""), "new_prompt": version,
                         "old_rating": r["rating"]["answer"], "verdict": verdict,
                         "answer": new["answer"], "trace": new["trace"], "usage": new["usage"]})

    # KB:PRIVACY counts only
    total = Counter(v for (_, v) in verdicts.elements())
    print(f"prompt {version}: " + ", ".join(f"{v} {total[v]}" for v in VERDICTS.values()))
    for rated in ORDER:
        row = {v: verdicts[(rated or "unrated", v)] for v in VERDICTS.values()}
        if any(row.values()):
            print(f"  rated {rated or 'unrated':<8} " + ", ".join(f"{v} {n}" for v, n in row.items()))


if __name__ == "__main__":
    main()
