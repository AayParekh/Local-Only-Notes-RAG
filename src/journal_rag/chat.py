"""chat.py - ask your notes in the terminal; every question runs the locked pipeline (spec §5.10).

    uv run python -m journal_rag.chat --dayone                 # Day One's entries (index as built by mcp_server)
    uv run python -m journal_rag.chat --notes-dir ~/Notes      # a folder of .md notes
    uv run python -m journal_rag.chat --dayone -q "What did I do this past week?"   # one question, then exit

Unlike an MCP chat client (oterm), no model decides whether to search: every question goes to the locked pipeline
(mcp_server.Notes.answer: retrieval, the v9 prompt, the citation check). Only the step before it, which notes to
search, is chosen per question:
  1. a date in the question, read by rules: "March 15", "2026-03-15", "3/15", "the week of June 2", "yesterday",
     "this past week", "last weekend", "last Tuesday", "3 days ago", "last month" -> the notes dated then;
  2. else, if the question has a cue word ("last", "first", "how often", ...), a local model names who or what it is
     about, as JSON forced by a schema (it cannot skip the step or answer instead): "the last time I saw Sam" ->
     the entries of the last day naming Sam; "how often" -> the dates, counted, with no answer model;
  3. else all notes.
Each answer prints with what was searched (with dates) and the cited sources.

Privacy: everything runs on this laptop (Ollama, the index in ~/.cache/journal-rag). Nothing is logged.
"""
import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import sys

from journal_rag import mcp_server
from journal_rag.mcp_server import (
    AnswerFailed,
    keyword_stems,
    load_server_config,
    MONTHS,
    Notes,
    parse_day,
    relative_span,
    WEEKDAYS,
)
from journal_rag.vault import cache_root, default_index_dir, FolderSource

# ---- step 1: dates, by rules ---------------------------------------------------------------------------------------
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_WEEKDAY = "|".join(WEEKDAYS)
_NUM = r"(?:\d+|a|an|one|two|three|four|five|six|seven|few|couple(?: of)?)"
CALENDAR = [   # most specific first; each match goes to parse_day
    rf"\b\d{{4}}-\d{{1,2}}-\d{{1,2}}\b",
    rf"\b(?:(?:{_WEEKDAY}),?\s+)?(?:{_MONTH})\.?\s+{_DAY}(?:,?\s+\d{{4}})?\b",
    rf"\b{_DAY}\s+(?:of\s+)?(?:{_MONTH})(?:,?\s+\d{{4}})?\b",
    r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b",
]
RELATIVE = [   # each match goes to relative_span
    r"\bday before yesterday\b", r"\byesterday\b", r"\btoday\b",
    rf"\b{_NUM} days? ago\b", rf"\b(?:this )?(?:past|last) {_NUM} days\b",
    r"\b(?:this )?past week\b", r"\bthis week\b", r"\b(?:last|previous) week\b", rf"\b{_NUM} weeks? ago\b",
    rf"\b(?:this )?(?:past|last) {_NUM} weeks\b",
    r"\b(?:this past|this|last|past) weekend\b", r"\b(?:over|on|during|at) the weekend\b",
    rf"\b(?:last|this past|past|this|on) (?:{_WEEKDAY})\b",
    r"\b(?:this|last|previous|this past|past) month\b",
]


def find_day(question, today):
    """(first day, number of days) for a date in the question, else None. "the week of <date>" covers 7 days."""
    q = question.lower()
    for pattern in CALENDAR:
        for m in re.finditer(pattern, q):
            try:
                start = parse_day(m.group(0), today)
            except ValueError:
                continue
            week = re.search(r"\bweek of\s*$", q[:m.start()])
            return start, 7 if week else 1
    for pattern in RELATIVE:
        m = re.search(pattern, q)
        if m:
            span = relative_span(m.group(0), today)
            if span is not None:
                return span
    return None


# ---- step 2: last / first / how often, a model naming the target ---------------------------------------------------
CUES = {"last": r"\b(?:last|latest|most recent(?:ly)?|recently)\b",
        "first": r"\b(?:first|earliest)\b",
        "count": r"\b(?:how often|how many times|every time|each time|which days|what days|list (?:all|every))\b"}
# KB:DECISION (2026-12-06) the model only names the target, in JSON forced by a schema, and only when a cue word is
# in the question: in oterm the chat model decided whether to search, and for some wordings it answered "not in
# your notes" without looking. A wrong kind here still searches (all notes); it never skips the pipeline.
ROUTE_SCHEMA = {"type": "object", "properties": {
    "kind": {"type": "string", "enum": ["last", "first", "count", "none"]},
    "target": {"type": "string"}}, "required": ["kind", "target"]}
ROUTE_PROMPT = """\
Classify a question about the user's own journal. Reply with JSON: {"kind": ..., "target": ...}.
kind "last": it asks about the LAST or most recent time of something ("when did I last see Sam?", "what did we talk
  about the last time I saw Sam?", "the most recent time I went climbing").
kind "first": it asks about the FIRST time ("when did I first meet Maya?", "my first climbing session").
kind "count": it asks how often, or for every time or date ("how often did I go running?", "every time I saw Leo").
kind "none": anything else, including "last" or "first" in another sense ("the last book I read", "my first job",
  "what did I do last summer").
target: for last/first/count, the person, place or thing, in the question's words, without "the", "my" or a
  possessive: "Sam", "climbing", "Riverside Gallery", "Joe's Pizza" -> "Joe's Pizza". For "none": "".
"""


def route(question, today, router_model):
    """("day", start, days) | ("last" | "first" | "count", target) | ("all",)."""
    span = find_day(question, today)
    if span is not None:
        return ("day", *span)
    cued = {k for k, pattern in CUES.items() if re.search(pattern, question.lower())}
    if not cued:
        return ("all",)
    from journal_rag.generate import client
    r = client().chat(model=router_model, format=ROUTE_SCHEMA, think=False, options={"temperature": 0},
                      messages=[{"role": "system", "content": ROUTE_PROMPT}, {"role": "user", "content": question}])
    try:
        got = json.loads(r.message.content)
        kind, target = got.get("kind"), str(got.get("target") or "").strip()
    except (json.JSONDecodeError, AttributeError):
        return ("all",)
    if kind in cued and keyword_stems(target):   # the kind must match a cue word actually in the question
        return (kind, target)
    return ("all",)


# ---- the loop ------------------------------------------------------------------------------------------------------
def respond(notes, question, router_model, today=None):
    """The reply to one question, as printable text."""
    today = today or date.today()
    r = route(question, today, router_model)
    with notes.lock:
        stats = notes.refresh()
        warn = mcp_server.warning(stats)
        if r[0] == "count":
            match, total, others, picks = notes.mentions(r[1], False, mcp_server.MAX_K)
            if match == "similar meaning":
                return f"No note mentions {r[1]!r}."
            c = notes.vault.chunks
            dates = [c.at[i, "date"] or "undated" for i, _ in picks]
            more = f" (newest {len(picks)} shown)" if total > len(picks) else ""
            return (f"{total} notes mention {r[1]!r}{more}:\n  " + ", ".join(dates)
                    + (f"\n  ({others} more mention only some of the words)" if others else "")
                    + (f"\n  ! {warn}" if warn else ""))
        span = r[1:] if r[0] == "day" else None
        target = r[1] if r[0] in ("last", "first") else ""
        a = notes.answer(question, span, target, r[0] == "first", warn)
    lines = [a["answer"], f"  searched: {a['scope']}"]
    cited = [s for s in a["sources"] if s["cited"]] or a["sources"]
    if cited:
        lines.append("  sources: " + "; ".join(f"[{s['passage']}] {s['title']}" for s in cited))
    if a["citation_check"] == "flagged":
        lines.append("  ! citation check flagged: " + "; ".join(a["problems"]))
    if a["warning"]:
        lines.append(f"  ! {a['warning']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--notes-dir", default=os.environ.get("NOTES_DIR"), help="folder of .md notes (or NOTES_DIR)")
    src.add_argument("--dayone", nargs="?", const="app", metavar="CLI", help="Day One's entries, through its MCP")
    ap.add_argument("--index-dir", help="where the index is kept (default ~/.cache/journal-rag/<source>)")
    ap.add_argument("--answer-model", help="Ollama model for answers (default: config.yaml llm_model)")
    ap.add_argument("--router-model", help="Ollama model that names the target of last/first/how-often questions "
                                           "(default: the answer model, so one copy is loaded)")
    ap.add_argument("-q", "--question", help="ask one question and exit")
    args = ap.parse_args()

    if args.dayone:
        from journal_rag.dayone import APP_CLI, DayOneSource
        source = DayOneSource(APP_CLI if args.dayone == "app" else args.dayone)
        default_dir = cache_root() / "dayone"
    elif args.notes_dir:
        source = FolderSource(args.notes_dir)
        default_dir = default_index_dir(args.notes_dir)
    else:
        ap.error("give --notes-dir (or NOTES_DIR) or --dayone")
    index_dir = Path(args.index_dir).expanduser() if args.index_dir else default_dir
    cfg = load_server_config(index_dir)
    if args.answer_model:
        cfg["llm_model"] = args.answer_model
    router = args.router_model or cfg["llm_model"]
    from journal_rag.generate import check_local
    check_local(cfg["llm_model"])
    check_local(router)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    mcp_server.LOG = False   # the server's progress lines (counts, timings) would interleave with the replies
    notes = Notes(source, index_dir, cfg)
    stats = notes.vault.refresh()   # a source that cannot be read keeps the saved index (stats["stale"])
    print(f"{stats['notes']} notes indexed" + (f" (not re-read: {stats['stale']})" if stats.get("stale") else "")
          + f"; answers by {cfg['llm_model']}. Today is {date.today():%A, %Y-%m-%d}.", file=sys.stderr)

    def ask(q):
        try:
            print(respond(notes, q, router), flush=True)
        except (AnswerFailed, mcp_server.ToolError) as e:
            print(f"! {e}", flush=True)

    if args.question:
        ask(args.question)
        return
    try:
        import readline  # noqa: F401  (arrow keys and history for input())
    except ImportError:
        pass
    print("Ask a question (empty line or Ctrl-D to quit).", file=sys.stderr)
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in ("quit", "exit"):
            break
        ask(q)


if __name__ == "__main__":
    main()
