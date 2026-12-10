"""chat.py - ask your notes in the terminal; every question runs the locked pipeline (spec §5.10).

    uv run python -m journal_rag.app.chat --dayone                 # Day One's entries (index as built by mcp_server)
    uv run python -m journal_rag.app.chat --notes-dir ~/Notes      # a folder of .md notes
    uv run python -m journal_rag.app.chat --dayone -q "What did I do this past week?"   # one question, then exit

Unlike an MCP chat client (oterm), no model decides whether to search: every question goes to the locked pipeline
(mcp_server.Notes.answer: retrieval, the v9 prompt, the citation check). Only the step before it, which notes to
search, is chosen per question:
  1. a date in the question, read by rules: "March 15", "2026-03-15", "3/15", "the week of June 2", "yesterday",
     "this past week", "last weekend", "last Tuesday", "3 days ago", "last month" -> the notes dated then;
  2. else, if the question has a cue word ("last", "first", "how often", ...), a local model names who or what it is
     about, as JSON forced by a schema (it cannot skip the step or answer instead): "the last time I saw Sam" ->
     the entries of the last day naming Sam; "how often" -> the dates, counted, with no answer model;
  3. else all notes.
Each reply shows its steps (▸ route: how the notes were chosen and why; ▸ search: which notes; ▸ answer: model,
citation check, tokens), then the answer and its sources. At exit: tokens, time and estimated electricity per
question (cost_summary).

Privacy: everything runs on this laptop (Ollama, the index in ~/.cache/journal-rag). Nothing is logged.
"""
import argparse
import calendar
from datetime import date, timedelta
import json
import os
from pathlib import Path
import re
import sys
import time

from journal_rag.app import mcp_server
from journal_rag.app.mcp_server import (
    AnswerFailed,
    keyword_stems,
    load_server_config,
    MONTHS,
    Notes,
    parse_day,
    relative_span,
    WEEKDAYS,
)
from journal_rag.app.vault import cache_root, default_index_dir, FolderSource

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


PERIOD = [   # a whole month or year: "in March", "in March 2026", "during 2025"
    rf"\b(?:in|during|throughout) ({_MONTH})\.?(?:,?\s+(\d{{4}}))?\b",
    r"\b(?:in|during|throughout) (\d{4})\b",
]


def find_period(question, today):
    """((first day, number of days), words) for a month or year in the question, else (None, ""). A month without
    a year is the most recent one (this year's if it has begun)."""
    q = question.lower()
    m = re.search(PERIOD[0], q)
    if m:
        month = MONTHS[m[1]]
        year = int(m[2]) if m[2] else (today.year if month <= today.month else today.year - 1)
        return (date(year, month, 1), calendar.monthrange(year, month)[1]), m.group(0)
    m = re.search(PERIOD[1], q)
    if m and 1900 <= int(m[1]) <= today.year:
        year = int(m[1])
        return (date(year, 1, 1), 366 if calendar.isleap(year) else 365), m.group(0)
    return None, ""


def find_day_match(question, today):
    """((first day, number of days), the words that gave it) for a date in the question, else (None, "")."""
    q = question.lower()
    for pattern in CALENDAR:
        for m in re.finditer(pattern, q):
            try:
                start = parse_day(m.group(0), today)
            except ValueError:
                continue
            week = re.search(r"\bweek of\s*$", q[:m.start()])
            return (start, 7 if week else 1), ("week of " if week else "") + m.group(0)
    for pattern in RELATIVE:
        m = re.search(pattern, q)
        if m:
            span = relative_span(m.group(0), today)
            if span is not None:
                return span, m.group(0)
    return None, ""


def find_day(question, today):
    """(first day, number of days) for a date in the question, else None. "the week of <date>" covers 7 days."""
    return find_day_match(question, today)[0]


# ---- step 2: when / last / first / how often, a model naming the target --------------------------------------------
CUES = {"last": r"\b(?:last|latest|most recent(?:ly)?|recently)\b",
        "first": r"\b(?:first|earliest)\b",
        "count": r"\b(?:how often|how many|every time|each time|which days|what days|list (?:all|every))\b",
        "when": r"^\W*(?:and |so |but )?when\b|\b(?:what|which) (?:days?|dates?)\b",
        "did": r"^\W*(?:and |so |but )?(?:did|have|has|had|was|were) (?:i|we)\b"}
# KB:DECISION (2026-12-06) the model only names the target, in JSON forced by a schema, and only when a cue word is
# in the question: in oterm the chat model decided whether to search, and for some wordings it answered "not in
# your notes" without looking. A wrong kind here still searches (all notes); it never skips the pipeline.
ROUTE_SCHEMA = {"type": "object", "properties": {
    "kind": {"type": "string", "enum": ["last", "first", "count", "when", "did", "none"]},
    "target": {"type": "string"}}, "required": ["kind", "target"]}
ROUTE_PROMPT = """\
Classify a question about the user's own journal. Reply with JSON: {"kind": ..., "target": ...}.
kind "last": it asks about the LAST or most recent time of something ("when did I last see Sam?", "what did we talk
  about the last time I saw Sam?", "the most recent time I went climbing").
kind "first": it asks about the FIRST time ("when did I first meet Maya?", "my first climbing session").
kind "count": it asks how often or how many times something happened, or for every time or date ("how often did
  I go running?", "how many dates did I go on with Sam?", "every time I saw Leo"). Not a quantity inside one event
  ("how many kg did I squat?", "how many people came?": those are "none").
kind "when": it asks WHEN something happened, without last or first ("when did I go bouldering?", "when was Maya's
  birthday?", "what day did I move?").
kind "did": a yes/no question about whether something happened or whether the user saw someone or went
  somewhere ("did I hang out with Sam in November?", "have I ever been to Lisbon?", "did I go climbing last week?").
kind "none": anything else, including "last" or "first" in another sense ("the last book I read", "my first job",
  "what did I do last summer").
target: for last/first/count/when/did, the person, place, thing or event, in the question's words, never a date or
  time ("in November", "last week" are not part of it), without "the", "my"
  or a possessive: "Sam", "climbing", "Riverside Gallery", "Joe's Pizza", "Maya's birthday", "bouldering". For a
  count, keep the kind of event with the person: "dates with Sam", "hikes with Leo". For "none": "".
"""


DATED_KINDS = ("when", "count", "did")   # kinds that combine with a date in the question


def route(question, today, router_model):
    """(decision, why, router tokens). decision: ("day" | "period", start, days) | ("last" | "first", target) |
    ("when" | "count" | "did", target[, (start, days)]) | ("all",); why: how it was reached, for the step lines;
    tokens: (prompt, reply) of the router call, (0, 0) if none. "period" is a whole month or year: undated notes are
    searched with it. A when/count/did question with a date ("did I see Sam in November?") keeps both."""
    span = date_kind = None
    for kind, (found, words) in (("day", find_day_match(question, today)), ("period", find_period(question, today))):
        if found is not None:
            span, date_kind = found, kind
            end = found[0] + timedelta(days=found[1] - 1)
            date_why = f'date rule: "{words}" -> {found[0].isoformat()}' + (f" to {end}" if found[1] > 1 else "")
            break
    cued = {k for k, pattern in CUES.items() if re.search(pattern, question.lower())}
    if span is not None and not cued & set(DATED_KINDS):
        return (date_kind, *span), date_why, (0, 0)
    if not cued:
        return ("all",), "no date or when/last/first/how-often/did words -> all notes", (0, 0)
    from journal_rag.core.generate import client
    r = client().chat(model=router_model, format=ROUTE_SCHEMA, think=False, options={"temperature": 0},
                      messages=[{"role": "system", "content": ROUTE_PROMPT}, {"role": "user", "content": question}])
    tokens = (int(getattr(r, "prompt_eval_count", 0) or 0), int(getattr(r, "eval_count", 0) or 0))
    said = (r.message.content or "").strip()
    try:
        got = json.loads(said)
        kind, target = got.get("kind"), str(got.get("target") or "").strip()
    except (json.JSONDecodeError, AttributeError):
        kind, target = None, ""
    why = f"cue word ({', '.join(sorted(cued))}); {router_model} said {said[:200]}"
    usable = kind in cued and keyword_stems(target)   # the kind must match a cue word actually in the question
    if usable and span is not None and kind in DATED_KINDS:
        return (kind, target, span), f"{why}; {date_why}", tokens
    if span is not None:   # a date and nothing usable alongside it: the date decides
        return (date_kind, *span), f"{why}; {date_why}", tokens
    if usable:
        return (kind, target), why, tokens
    return ("all",), why + " -> not used, all notes", tokens


# ---- step 0: a follow-up, rewritten to stand alone -----------------------------------------------------------------
# KB:DECISION (2026-12-06) follow-ups: with earlier turns, a local model rewrites the question to stand alone (who
# "she" is, which day "that" was) in JSON forced by a schema; routing and the locked pipeline then see only the
# rewritten question. The rewrite is shown as a step. History stays with the client (the browser tab); the server keeps
# none, and only the last MAX_TURNS turns, cut to MAX_TURN_CHARS each, are sent.
MAX_TURNS, MAX_TURN_CHARS = 3, 800
REWRITE_SCHEMA = {"type": "object", "properties": {"standalone": {"type": "string"}}, "required": ["standalone"]}
REWRITE_PROMPT = """\
You rewrite a follow-up question about the user's own journal so that it can be understood on its own.
Use the earlier questions and answers only to fill in what the follow-up leaves out: who "she", "he" or "they" is,
which place or event "there", "that" or "it" is. Add a date ONLY if the follow-up points at one ("that day", "the
day before", "then"), copied exactly as YYYY-MM-DD from the answers; never add a month, season or year otherwise.
Keep the user's wording otherwise. Do not answer it and do not add anything else from the answers. If the question
already stands on its own, return it unchanged.
Reply with JSON: {"standalone": "..."}.
Example: earlier "When did I last see Sam?" answered "On 2026-05-02, at Riverside Gallery [1]." Follow-up "what did
we talk about?" -> {"standalone": "What did Sam and I talk about at Riverside Gallery on 2026-05-02?"}
"""


def clean_history(history):
    """The last MAX_TURNS {"q", "a"} turns, as strings cut to MAX_TURN_CHARS; anything malformed is dropped."""
    turns = []
    for t in (history or [])[-MAX_TURNS:]:
        if isinstance(t, dict) and isinstance(t.get("q"), str) and isinstance(t.get("a"), str) and t["q"].strip():
            turns.append({"q": t["q"].strip()[:MAX_TURN_CHARS], "a": t["a"].strip()[:MAX_TURN_CHARS]})
    return turns


def standalone(question, history, model):
    """(the question rewritten to stand alone, router tokens). Unchanged, with no model call, if there is no history."""
    turns = clean_history(history)
    if not turns:
        return question, (0, 0)
    from journal_rag.core.generate import client
    earlier = "\n\n".join(f"Question: {t['q']}\nAnswer: {t['a']}" for t in turns)
    r = client().chat(model=model, format=REWRITE_SCHEMA, think=False, options={"temperature": 0},
                      messages=[{"role": "system", "content": REWRITE_PROMPT},
                                {"role": "user", "content": f"Earlier:\n{earlier}\n\nFollow-up: {question}"}])
    tokens = (int(getattr(r, "prompt_eval_count", 0) or 0), int(getattr(r, "eval_count", 0) or 0))
    try:
        new = str(json.loads(r.message.content or "").get("standalone") or "").strip()
    except (json.JSONDecodeError, AttributeError):
        new = ""
    return (new[:MAX_TURN_CHARS] if new else question), tokens


# ---- the loop ------------------------------------------------------------------------------------------------------
NOT_FOUND = re.compile(r"^\W*NOT FOUND\W*$")


def dated_title(day, title):
    """"<date> · <title>" for a list line, without the date twice when the title starts with it (Day One titles)."""
    return title if day and title.startswith(day) else f"{day or 'undated'} · {title}"
SECOND_LOOK_NOTES = 4
WHEN_LISTED = 10


def reply(notes, question, router_model, today=None, on_step=None, history=None):
    """One question, answered: {"steps": [step lines], "answer": text, "sources": ["[n] title"], "passages": every
    passage the answer model read, [{"n", "title", "cited", "text"}], "flags": [warnings],
    "usage": router and answer tokens, and seconds, "question": the question as answered (rewritten if a follow-up)}.
    on_step(line) is called as each step happens (the web page shows them live). history: earlier turns of this
    conversation, [{"q", "a"}], oldest first. The terminal (respond) and the web page (web.py) show the result."""
    today = today or date.today()
    t0 = time.perf_counter()
    out = {"steps": [], "answer": "", "sources": [], "passages": [], "flags": [],
           "usage": {"router_prompt": 0, "router_reply": 0, "prompt": 0, "reply": 0}}
    # KB:PRIVACY trace holds kinds, counts and booleans only, never text: feedback.py exports it for failure analysis.
    trace = out["trace"] = {"follow_up": "none", "route": "", "dated": False, "answer_runs": 0, "passages": 0,
                            "citation_check": "none", "second_look": False, "not_found": False, "listed": 0,
                            "label": ""}   # label: the answer prompt's router label (fact, list, opinion, ...)

    def step(line):
        out["steps"].append(line)
        if on_step:
            on_step(line)

    if clean_history(history):
        asked = question
        question, tokens = standalone(question, history, router_model)
        out["usage"].update(router_prompt=tokens[0], router_reply=tokens[1])
        step(f"follow-up: rewritten as \"{question}\"" if question != asked else "follow-up: stands on its own, kept")
        trace["follow_up"] = "rewritten" if question != asked else "kept"
    out["question"] = question
    r, why, router_tokens = route(question, today, router_model)
    trace["route"] = r[0]
    trace["dated"] = r[0] in ("day", "period") or (len(r) > 2 and r[2] is not None)
    out["usage"]["router_prompt"] += router_tokens[0]
    out["usage"]["router_reply"] += router_tokens[1]
    step(f"route: {why}")
    model = notes.cfg["llm_model"]

    def run(**kw):
        shown = []

        def on_scope(scope):
            shown.append(scope)
            step(f"search: {scope}; writing with {model}")
        a = notes.answer(question, warn=warn, on_scope=on_scope, **kw)
        if not shown:   # no notes in scope: no model ran
            step(f"search: {a['scope']}")
        out["usage"]["prompt"] += a["prompt_tokens"]
        out["usage"]["reply"] += a["reply_tokens"]
        trace["answer_runs"] += 1
        trace["label"] = a.get("label", "")
        if a["prompt_tokens"]:
            kind = f"{a['label']} question, " if a.get("label") else ""   # the answer prompt's router label
            step(f"answer: {kind}{len(a['sources'])} passages, citation check {a['citation_check']}, "
                 f"{a['prompt_tokens']:,} prompt + {a['reply_tokens']:,} reply tokens")
        return a

    with notes.lock:
        stats = notes.refresh()
        warn = mcp_server.warning(stats)
        extra = ""
        if r[0] in DATED_KINDS:
            target = r[1]
            span = r[2] if len(r) > 2 else None
            first_day = span[0].isoformat() if span else ""
            last_day = (span[0] + timedelta(days=span[1] - 1)).isoformat() if span else ""
            during = (f" dated {first_day}" + (f" to {last_day}" if last_day != first_day else "")) if span else ""

            def inside(d):
                return span is None or (bool(d) and first_day <= d <= last_day)
            c = notes.vault.chunks
            match, _, _, picks = notes.mentions(target, False, 100_000)   # every note naming it, newest first
            named = [] if match == "similar meaning" else [(i, m) for i, m in picks if inside(c.at[i, "date"])]
            outside = [] if match == "similar meaning" else [(i, m) for i, m in picks if not inside(c.at[i, "date"])]
        if r[0] == "count":
            # by title first (the owner's own summaries: "Date with Sam"), else by any mention in the text
            titled = [t for t in notes.titled(target) if inside(t[1])]
            if titled:
                n = trace["listed"] = len(titled)
                step(f"count: {n} note title{'s hold' if n != 1 else ' holds'} every word of {target!r}{during}")
                listed = [dated_title(d, t) for _, d, t in titled[:mcp_server.MAX_K]]
                more = f" (newest {mcp_server.MAX_K} shown)" if n > mcp_server.MAX_K else ""
                out["answer"] = (f"{n} note{'s are' if n != 1 else ' is'} titled with {target!r}{during}{more}:\n  "
                                 + "\n  ".join(listed)
                                 + (f"\n({len(named)} notes{during} mention it anywhere, titles included.)"
                                    if match == "all words" and len(named) > n else ""))
            elif not named:
                step(f"count: no note{during} names {target!r}")
                out["answer"] = f"No note{during} mentions {target!r}."
            else:
                n = trace["listed"] = len(named)
                step(f"count: no title holds every word of {target!r}; counting notes{during} that mention it")
                listed = [dated_title(c.at[i, "date"], c.at[i, "title"]) for i, _ in named[:mcp_server.MAX_K]]
                more = f" (newest {mcp_server.MAX_K} shown)" if n > mcp_server.MAX_K else ""
                some = " (no note holds every word; these hold the most)" if match == "some words" else ""
                out["answer"] = (f"{n} note{'s mention' if n != 1 else ' mentions'} {target!r}{during}{more}{some}:"
                                 + "\n  " + "\n  ".join(listed))
            a = None
        elif r[0] in ("when", "did"):
            # KB:DECISION (2026-12-06) "when did I ..." and "did I ... (in <period>)?": the notes naming the target (in the
            # period, if one is given) are searched by the pipeline, and their dates and titles from the index are
            # listed under its answer. The answer model had used an entry's own "today" instead of its date, and said
            # NOT FOUND to "did I hang out with <person> in November?" over an entry that was only a title naming them.
            if not named:
                # KB:DECISION (2026-12-10) no note (in the period) names the target word for word: search those notes
                # by meaning anyway ("my sister" for her name, "Samantha" for "Sam"); only if that finds nothing is
                # the answer "no note names it", with the notes naming it at other times.
                where = f"the notes{during}" if span else "all notes"
                step(f"{r[0]}: no note{during} names {target!r}; searching {where} by meaning")
                a = run(span=span, scope=f"all notes (none names {target!r} word for word)", dated=True)
                if NOT_FOUND.match(a["answer"]) or not a["sources"]:
                    out["answer"] = f"No note{during} names {target!r}, and searching {where} by meaning found nothing."
                    if outside:
                        out["answer"] += f"\n\nNotes that name it at other times (newest {min(5, len(outside))}):\n" + \
                            "\n".join(f"  {dated_title(c.at[i, 'date'], c.at[i, 'title'])}" for i, _ in outside[:5])
                    a = None
            else:
                n = trace["listed"] = len(named)
                ids = [c.at[i, "note_id"] for i, _ in named]
                a = run(ids=ids, scope=f"the {n} note{'s' if n > 1 else ''}{during} naming {target!r}")
                if NOT_FOUND.match(a["answer"]):
                    a = {**a, "answer": f"The passages do not say it in so many words; the notes{during} that name "
                                        f"{target!r} are listed below."}
                listed = [dated_title(c.at[i, "date"], c.at[i, "title"]) for i, _ in named[:WHEN_LISTED]]
                more = f" (newest {WHEN_LISTED} of {n})" if n > WHEN_LISTED else ""
                extra = f"\n\nNotes{during} that name {target!r}{more}:\n" + "\n".join(f"  {x}" for x in listed)
        else:
            span = r[1:] if r[0] in ("day", "period") else None
            target = r[1] if r[0] in ("last", "first") else ""
            a = run(span=span, target=target, oldest=r[0] == "first", undated=r[0] == "period")
            if NOT_FOUND.match(a["answer"]) and r[0] in ("all", "period") and a["sources"]:
                # KB:DECISION (2026-12-06) a second look after NOT FOUND: the best-matching notes searched again on
                # their own, so more of each (k_final passages among 4 notes, not 10 spread over many) reaches the
                # answer model. The owner's case: the note titled for a call ranked 4th, the call's passage was not
                # among the 10, and the answer was NOT FOUND. Not evaluated on the question set.
                top = list(dict.fromkeys(x["note_id"] for x in a["sources"]))[:SECOND_LOOK_NOTES]
                titles = "; ".join(dict.fromkeys(x["title"] for x in a["sources"] if x["note_id"] in top))
                again = run(ids=top, scope=f"second look after NOT FOUND, the {len(top)} best-matching notes: {titles}")
                trace["second_look"] = True
                if not NOT_FOUND.match(again["answer"]):
                    a = again
        if a is None and warn:
            out["flags"].append(warn)
        if a is not None:
            trace.update(not_found=bool(NOT_FOUND.match(a["answer"])), passages=len(a["sources"]),
                         citation_check=a["citation_check"])
            out["answer"] = a["answer"] + extra
            cited = [x for x in a["sources"] if x["cited"]] or a["sources"]
            out["sources"] = [f"[{x['passage']}] {x['title']}" for x in cited]
            texts = a.get("passages", [])
            out["passages"] = [{"n": x["passage"], "title": x["title"], "cited": x["cited"],
                                "text": texts[x["passage"] - 1] if x["passage"] <= len(texts) else ""}
                               for x in a["sources"]]
            if a["citation_check"] == "flagged":
                out["flags"].append("citation check flagged: " + "; ".join(a["problems"]))
            if a["warning"]:
                out["flags"].append(a["warning"])
    # what this turn leaves for a follow-up's rewrite: the answer and the notes it came from, with their dates
    # (an answer often has no date of its own; without this the rewrite once made up a year)
    searched = [x.removeprefix("search: ").split("; writing with")[0] for x in out["steps"] if x.startswith("search: ")]
    out["memory"] = out["answer"] + "".join(f"\n(searched: {x})" for x in searched) + \
        (f"\n(sources: {'; '.join(out['sources'])})" if out["sources"] else "")
    out["usage"]["seconds"] = time.perf_counter() - t0
    return out


def usage_line(u):
    if not (u["router_prompt"] or u["prompt"]):
        return ""
    return (f"{u['seconds']:.1f} s; {u['router_prompt'] + u['prompt']:,} prompt + "
            f"{u['router_reply'] + u['reply']:,} reply tokens, all local")


def respond(notes, question, router_model, today=None, steps=True, history=None):
    """(the reply to one question as printable text, usage)."""
    r = reply(notes, question, router_model, today, history=history)
    return format_reply(r, steps), r["usage"]


def format_reply(r, steps=True):
    """A reply (chat.reply) as terminal text."""
    lines = [f"▸ {x}" for x in r["steps"]] if steps else []
    lines.append(r["answer"])
    if r["sources"]:
        lines.append("  sources: " + "; ".join(r["sources"]))
    lines += [f"  ! {x}" for x in r["flags"]]
    if usage_line(r["usage"]):
        lines.append(f"  ({usage_line(r['usage'])})")
    return "\n".join(lines)


# KB:LIMIT (2026-12-06) the electricity estimate is assumed, not measured: an Apple-silicon laptop's package power
# while a ~4B model generates is taken as WATTS, at an average US home price. There is no API cost: all local.
WATTS, USD_PER_KWH = 30, 0.17


def cost_summary(usages):
    """Per-question averages of a session's tokens, time and estimated electricity."""
    n = len(usages)
    if not n:
        return ""
    total = {k: sum(u[k] for u in usages) for k in usages[0]}
    secs = total["seconds"]
    wh = WATTS * secs / 3600
    return (f"{n} question{'s' if n > 1 else ''}: per question {total['router_prompt'] / n + total['prompt'] / n:,.0f} "
            f"prompt + {total['router_reply'] / n + total['reply'] / n:,.0f} reply tokens "
            f"(router {(total['router_prompt'] + total['router_reply']) / n:,.0f}), {secs / n:.1f} s; "
            f"about {wh / n * 1000:.0f} mWh = ${wh / n / 1000 * USD_PER_KWH:.6f} of electricity "
            f"(assumed {WATTS} W, ${USD_PER_KWH}/kWh); API cost $0 (all local).")


def add_source_args(ap):
    """The options chat.py and web.py share: which notes, where the index is, which models."""
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--notes-dir", default=os.environ.get("NOTES_DIR"), help="folder of .md notes (or NOTES_DIR)")
    src.add_argument("--dayone", nargs="?", const="app", metavar="CLI", help="Day One's entries, through its MCP")
    ap.add_argument("--index-dir", help="where the index is kept (default ~/.cache/journal-rag/<source>)")
    ap.add_argument("--answer-model", help="Ollama model for answers (default: config.yaml llm_model)")
    ap.add_argument("--prompt-version", help="answer prompt, a key of generate.VARIANTS "
                                             "(default: config.yaml prompt_version)")
    ap.add_argument("--router-model", help="Ollama model that names the target of last/first/how-often questions "
                                           "(default: the answer model, so one copy is loaded)")


def find_index_dir(ap, args):
    """Where the index (and web.py's feedback log) for the parsed options is kept."""
    if args.index_dir:
        return Path(args.index_dir).expanduser()
    if args.dayone:
        return cache_root() / "dayone"
    if args.notes_dir:
        return default_index_dir(args.notes_dir)
    ap.error("give --notes-dir (or NOTES_DIR) or --dayone")


def open_notes(ap, args):
    """(Notes, router model, refresh counts) for the parsed options; the index is brought up to date."""
    if args.dayone:
        from journal_rag.app.dayone import APP_CLI, DayOneSource
        source = DayOneSource(APP_CLI if args.dayone == "app" else args.dayone)
    elif args.notes_dir:
        source = FolderSource(args.notes_dir)
    else:
        ap.error("give --notes-dir (or NOTES_DIR) or --dayone")
    index_dir = find_index_dir(ap, args)
    cfg = load_server_config(index_dir)
    if args.answer_model:
        cfg["llm_model"] = args.answer_model
    if args.prompt_version:
        cfg["prompt_version"] = args.prompt_version
    from journal_rag.core.generate import variant
    variant(cfg)   # an unknown version stops here, not at the first question
    router = args.router_model or cfg["llm_model"]
    from journal_rag.core.generate import check_local
    check_local(cfg["llm_model"])
    check_local(router)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    mcp_server.LOG = False   # the server's progress lines (counts, timings) would interleave with the replies
    notes = Notes(source, index_dir, cfg)
    stats = notes.vault.refresh()   # a source that cannot be read keeps the saved index (stats["stale"])
    print(f"{stats['notes']} notes indexed" + (f" (not re-read: {stats['stale']})" if stats.get("stale") else "")
          + f"; answers by {cfg['llm_model']} (prompt {cfg['prompt_version']}). Today is {date.today():%A, %Y-%m-%d}.", file=sys.stderr)
    return notes, router, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(ap)
    ap.add_argument("-q", "--question", help="ask one question and exit")
    ap.add_argument("--quiet", action="store_true", help="hide the ▸ step lines (route, search, answer model)")
    args = ap.parse_args()
    notes, router, _ = open_notes(ap, args)

    usages, history = [], []

    def ask(q):
        try:
            r = reply(notes, q, router, history=history)
        except (AnswerFailed, mcp_server.ToolError) as e:
            print(f"! {e}", flush=True)
            return
        usages.append(r["usage"])
        history.append({"q": r["question"], "a": r["memory"]})
        print(format_reply(r, steps=not args.quiet), flush=True)

    if args.question:
        ask(args.question)
    else:
        try:
            import readline  # noqa: F401  (arrow keys and history for input())
        except ImportError:
            pass
        print("Ask a question; follow-ups use the conversation so far. /new starts over; an empty line or Ctrl-D "
              "quits.", file=sys.stderr)
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("quit", "exit"):
                break
            if q.lower() == "/new":
                history.clear()
                print("(new conversation)", file=sys.stderr)
                continue
            ask(q)
    if usages:
        print("\n" + cost_summary(usages), file=sys.stderr)

if __name__ == "__main__":
    main()
