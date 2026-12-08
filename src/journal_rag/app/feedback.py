"""feedback.py - ratings given on the web page (web.py), and a text-free export of them for failure analysis.

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.app.feedback --dayone          # summary + export
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.app.feedback --notes-dir ~/Notes --out ~/Desktop/feedback.jsonl

Each answer on the page has quick buttons: the answer (good / partial / wrong), its citations (right / partly /
wrong / none shown), an optional reason and an optional private note. Every click appends the whole record (question,
answer, steps, sources, the reply's trace, models, commit, rating) to <index dir>/feedback.jsonl; the latest line
for an answer id wins.

This script prints counts and writes an export with ratings, reasons, route kinds, counts, tokens and timings only:
no question, answer, step, title or note text. That export is the file to hand to Claude for a failure analysis.

Privacy: feedback.jsonl holds note-derived text, so it stays owner-only (0600) next to the index and is never exported.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from journal_rag.app import chat

FILE = "feedback.jsonl"
EXPORT = "feedback_export.jsonl"
# KB:DECISION (2026-12-06) one vocabulary for the page, the server's check and the export; web.py sends it in /info.
ANSWER = {"good": "Good", "partial": "Partial", "wrong": "Wrong"}
CITATIONS = {"right": "Right", "partly": "Partly", "wrong": "Wrong", "none": "None shown"}
REASONS = {
    "missed_note": "missed a note that has it",
    "wrong_note": "answered from the wrong note",
    "not_found": "said not found, but it is there",
    "made_up": "made something up",
    "wrong_date": "wrong date or period",
    "count_off": "count or list is off",
    "incomplete": "right but incomplete",
    "misread": "misread the question",
    "follow_up": "follow-up misunderstood",
    "slow": "too slow",
    "other": "other (see note)",
}
MAX_NOTE_CHARS = 1000


def clean_rating(body):
    """The rating fields from a page request, checked against the vocabulary; ValueError if any is unknown."""
    rating = {"answer": body.get("answer") or "", "citations": body.get("citations") or "",
              "reason": body.get("reason") or "", "note": str(body.get("note") or "")[:MAX_NOTE_CHARS].strip()}
    for key, allowed in (("answer", ANSWER), ("citations", CITATIONS), ("reason", REASONS)):
        if rating[key] and rating[key] not in allowed:
            raise ValueError(f"unknown {key}: {rating[key]!r}")
    return rating


def append(index_dir, record):
    """Add one record to the private log (created owner-only)."""
    path = Path(index_dir) / FILE
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def latest(index_dir):
    """{answer id: its latest record}, in the order the answers were first rated."""
    path = Path(index_dir) / FILE
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def redact(r):
    """One record without any text: what the export keeps."""
    # KB:PRIVACY (§2) ids, vocabulary words, kinds, counts, tokens and timings only. The owner's note, the question,
    # answer, steps, source titles and flags (they quote targets and titles) are left out; flags become their kinds.
    rating = r["rating"]
    flags = r.get("flags", [])
    return {
        "id": r["id"], "chat": r.get("chat", ""), "turn": r.get("turn", 0), "saved_at": r["saved_at"],
        "answer": rating["answer"], "citations": rating["citations"], "reason": rating["reason"],
        "has_note": bool(rating["note"]),
        "model": r.get("model", ""), "router": r.get("router", ""), "prompt_version": r.get("prompt_version", ""),
        "commit": r.get("commit", ""),
        "question_words": len(r.get("asked", "").split()), "sources_shown": len(r.get("sources", [])),
        "flag_kinds": sorted({"citation" if f.startswith("citation check") else "index" for f in flags}),
        "trace": r.get("trace", {}), "usage": r.get("usage", {}),
    }


def summary(records):
    """Printable counts: ratings overall, by route kind, and the reasons given."""
    rated = [r for r in records if r["rating"]["answer"]]
    lines = [f"{len(records)} answers rated ({len(rated)} with an answer rating)"]
    if not rated:
        return "\n".join(lines)
    by = Counter(r["rating"]["answer"] for r in rated)
    lines.append("answer:    " + ", ".join(f"{k} {by[k]}" for k in ANSWER if by[k]))
    cites = Counter(r["rating"]["citations"] or "unrated" for r in records)
    lines.append("citations: " + ", ".join(f"{k} {n}" for k, n in cites.most_common()))
    lines.append("by route (good / partial / wrong):")
    routes = Counter((r.get("trace", {}).get("route") or "?", r["rating"]["answer"]) for r in rated)
    for kind in sorted({k for k, _ in routes}):
        lines.append(f"  {kind:<7} " + " / ".join(str(routes[(kind, a)]) for a in ANSWER))
    labels = Counter((r.get("trace", {}).get("label") or "-", r["rating"]["answer"]) for r in rated)
    lines.append("by answer prompt's question type (good / partial / wrong; - = no answer model ran or not recorded):")
    for label in sorted({k for k, _ in labels}):
        lines.append(f"  {label:<10} " + " / ".join(str(labels[(label, a)]) for a in ANSWER))
    reasons = Counter(r["rating"]["reason"] for r in records if r["rating"]["reason"])
    if reasons:
        lines.append("reasons:")
        lines += [f"  {n:>3}  {REASONS[k]}" for k, n in reasons.most_common()]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    chat.add_source_args(ap)
    ap.add_argument("--out", help=f"where to write the text-free export (default <index dir>/{EXPORT})")
    args = ap.parse_args()
    index_dir = chat.find_index_dir(ap, args)
    records = list(latest(index_dir).values())
    print(summary(records))   # KB:PRIVACY counts and vocabulary words only
    if records:
        out = Path(args.out).expanduser() if args.out else index_dir / EXPORT
        out.write_text("".join(json.dumps(redact(r)) + "\n" for r in records), encoding="utf-8")
        print(f"text-free export: {out}")
        print(f"(the full log with question and answer text stays in {index_dir / FILE})")


if __name__ == "__main__":
    main()
