"""tool_route_eval.py - which chat model picks the right notes tool and arguments (spec §5.10).

    uv run python -m journal_rag.evals.tool_route_eval                         # lfm3:1.7b and gemma4:e4b, thinking off
    uv run python -m journal_rag.evals.tool_route_eval --models lfm3:1.7b --show-fails

The chat client's model (oterm's) only routes: it picks a tool and its arguments, and ask_notes' locked pipeline
writes the answer. This sends each question below once to each model through Ollama, with the server's own tool
definitions (as oterm names them: notes_<tool>) and its INSTRUCTIONS as the system prompt, and scores the FIRST tool
call by what the server would do with it: which notes ask_notes would search (all, the ones on a resolved day or
span, or the newest/oldest entry naming the keywords), or which other tool. Wording does not matter, only outcome:
day="2026-11-30" with days=7 scores the same as day="this past week" when they resolve to the same span.

KB:PRIVACY made-up questions and names only; nothing reads the notes or the index. Models must run on this laptop.
KB:LIMIT one sample per question at temperature 0.1 (the chat's); routing a real chat also sees earlier turns.
"""
import argparse
import asyncio
from collections import defaultdict
from datetime import date
import tempfile
import time

from mcp import Client

from journal_rag.app import mcp_server
from journal_rag.app.vault import FolderSource
from journal_rag.core import generate

PREFIX = "notes_"   # oterm prefixes each tool with its server's name
DEFAULT_RUNS = ["lfm3:1.7b", "gemma4:e4b"]
# KB:DECISION (2026-12-06) after the "never answer before calling a tool" line, with 8 fact questions added: e4b
# 49/52 ("How much do I weigh?" still answered without a tool). Before that, results with ask_notes + mentions_by_date offered (the server's default): gemma4:e4b 44/44
# (after instruction fixes drawn from these same questions, so flattering), lfm3:1.7b 38/44 (first time 1/4). With all
# four tools: e4b 35/44, lfm3 26/44. lfm3 with thinking 28/44 at 8.9 s median; qwen2.5:1.5b 3/44 (rarely calls a tool).

ALL = ("all",)
SEARCH = ("search",)


def day(text, days=1):
    return ("day", text, days)


def last(words):
    return ("mention", words, False)


def first(words):
    return ("mention", words, True)


def count(words):
    return ("list", words)


def when(words):   # chat.route only: the notes naming the words, searched, with their dates listed
    return ("when", words)


def did(words, during=""):   # chat.route only: did it happen (in the period `during`, e.g. "in november")
    return ("did", words, during)


# (category, question, acceptable outcomes). Names and places are made up.
QUESTIONS = [
    ("plain", "What did I cook for Sam's dinner party?", [ALL]),
    ("plain", "When did I go to Riverside Gallery?", [ALL, when("Riverside Gallery")]),
    ("plain", "What did Maya say about her new job?", [ALL]),
    ("plain", "How did my half marathon go?", [ALL]),
    ("plain", "What exercises did Leo show me at the gym?", [ALL]),
    ("plain", "What did I think of the movie Arrival?", [ALL]),
    ("plain", "What did I buy at the farmers market?", [ALL]),
    ("plain", "Why did I decide to stop drinking coffee?", [ALL]),
    ("fact", "When was Maya's birthday?", [ALL, when("Maya's birthday")]),
    ("fact", "What is my best squat?", [ALL]),
    ("fact", "Who is Leo?", [ALL]),
    ("fact", "Did I ever go to Lisbon?", [ALL, did("Lisbon")]),
    ("fact", "What's my favourite pasta recipe?", [ALL]),
    ("fact", "How much do I weigh?", [ALL]),
    ("fact", "What is my bench press PR?", [ALL]),
    ("fact", "Where does Maya work?", [ALL]),
    ("event", "What happened on Maya's birthday?", [ALL]),
    ("event", "What happened at Sam's birthday party?", [ALL]),
    ("event", "What did we do on the trip to Lisbon?", [ALL]),
    ("event", "How was Thanksgiving dinner at my aunt's?", [ALL]),
    ("event", "How was the wedding in Austin?", [ALL]),
    ("event", "What happened at the office holiday party?", [ALL]),
    ("calendar", "What happened on March 15?", [day("March 15")]),
    ("calendar", "What did I do on Sunday, March 15th?", [day("March 15")]),
    ("calendar", "What did I write on 2026-02-03?", [day("2026-02-03")]),
    ("calendar", "What did I do the week of June 2?", [day("June 2", 7)]),
    ("calendar", "What happened on 3/15?", [day("March 15")]),
    ("calendar", "What did I do on October 9th?", [day("October 9")]),
    ("relative", "What happened this past week?", [day("this past week"), day("this week")]),
    ("relative", "What did I do yesterday?", [day("yesterday")]),
    ("relative", "What did I do last weekend?", [day("last weekend"), day("this weekend")]),
    ("relative", "What happened last Tuesday?", [day("last tuesday"), day("tuesday")]),
    ("relative", "What did I do 3 days ago?", [day("3 days ago")]),
    ("relative", "What happened last month?", [day("last month"), day("past month")]),
    ("relative", "What have I been up to the past few days?", [day("past 3 days")]),
    ("relative", "What did I do today?", [day("today")]),
    ("last", "What did I talk about the last time I saw Sam?", [last("Sam")]),
    ("last", "When did I last go climbing?", [last("climbing")]),
    ("last", "When was the last time I went to the dentist?", [last("dentist")]),
    ("last", "What did Maya and I do the last time we hung out?", [last("Maya")]),
    ("last", "When did I last see Leo?", [last("Leo")]),
    ("last", "What did I order the last time I went to Joe's Pizza?", [last("Joe's Pizza"), last("Joe Pizza")]),
    ("first", "When was the first time I met Maya?", [first("Maya")]),
    # "climbing session" also works: with no note holding both words, the notes with the most of them are used
    ("first", "What was my first climbing session like?", [first("climbing"), first("climbing session")]),
    ("first", "When did I first go to Riverside Gallery?", [first("Riverside Gallery")]),
    ("first", "The first time I saw Leo, what did we do?", [first("Leo")]),
    ("count", "How often did I go climbing?", [count("climbing")]),
    ("count", "List every time I saw Sam.", [count("Sam")]),
    ("count", "How many times did I mention Maya?", [count("Maya")]),
    ("count", "On which days did I go running?", [count("running"), when("running")]),   # both list the dates
    ("count", "How many dates did I go on with Sam?", [count("dates with Sam")]),
    ("fact", "How many kg did I squat at my best?", [ALL]),
    ("did", "Did I hang out with Sam in November?", [did("Sam", "in november"), ALL]),
    ("did", "Did I go climbing last week?", [did("climbing", "last week"), day("last week"), ALL]),
    ("did", "Did I see Leo this past week?", [did("Leo", "this past week"), day("this past week"), ALL]),
    ("did", "Have I ever been to Austin?", [did("Austin"), ALL]),
    # search_notes when offered (--tools all); with the chat's default tools, ask_notes is right too
    ("passages", "Show me the passages where I wrote about anxiety.", [SEARCH, ALL]),
    ("passages", "Quote exactly what I wrote about the bookshelf project.", [SEARCH, ALL]),
]


def resolve(outcome, today):
    """An expected outcome in the form calls are compared in."""
    kind = outcome[0]
    if kind == "day":
        start, days = mcp_server.parse_span(outcome[1], today, outcome[2])
        return ("day", start.isoformat(), days)
    if kind == "mention":
        return ("mention", frozenset(mcp_server.keyword_stems(outcome[1])), outcome[2])
    if kind in ("list", "when"):
        return (kind, frozenset(mcp_server.keyword_stems(outcome[1])))
    if kind == "did":
        from journal_rag.app import chat
        span = (chat.find_day(outcome[2], today) or chat.find_period(outcome[2], today)[0]) if outcome[2] else None
        return ("did", frozenset(mcp_server.keyword_stems(outcome[1])), span and (span[0].isoformat(), span[1]))
    return outcome


def outcome_of(call, today):
    """What the server would do with a tool call: the same forms as resolve()."""
    if call is None:
        return ("no tool call",)
    name, args = call
    name = name.removeprefix(PREFIX)
    if name == "ask_notes":
        d = str(args.get("day") or "").strip()
        if d:
            try:
                days = max(1, min(int(args.get("days") or 1), 31))
                start, days = mcp_server.parse_span(d, today, days)
                return ("day", start.isoformat(), days)
            except (ValueError, TypeError):
                pass   # the server searches all notes then, unless a mention narrows it
        last_of = str(args.get("last_time_of") or "").strip()
        first_of = str(args.get("first_time_of") or "").strip()
        target, oldest = (last_of, False) if last_of else (first_of, True)
        if target and mcp_server.keyword_stems(target):
            return ("mention", frozenset(mcp_server.keyword_stems(target)), oldest)
        return ALL
    if name == "mentions_by_date":
        return ("list", frozenset(mcp_server.keyword_stems(str(args.get("words") or ""))))
    if name in ("search_notes", "read_note"):
        return SEARCH
    return (f"unknown tool {name}",)


async def tool_specs():
    """The server's tools, as Ollama's tool format, named as oterm names them."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = mcp_server.load_server_config(tmp)
        notes = mcp_server.Notes(FolderSource(mcp_server.REPO_ROOT / "examples" / "notes"), tmp, cfg,
                                 model=object(), embed_docs=lambda t: None)
        async with Client(mcp_server.build_server(notes)) as c:
            tools = (await c.list_tools()).tools
    return [{"type": "function", "function": {"name": PREFIX + t.name, "description": t.description or "",
                                              "parameters": t.input_schema}} for t in tools]


def first_call(model, think, tools, question):
    kwargs = {"think": think} if think is not None else {}
    r = generate.client().chat(model=model, tools=tools, options={"temperature": 0.1, "num_ctx": 8192},
                               messages=[{"role": "system", "content": mcp_server.INSTRUCTIONS},
                                         {"role": "user", "content": question}], **kwargs)
    calls = r.message.tool_calls or []
    if not calls:
        return None, (r.message.content or "")[:120]
    return (calls[0].function.name, dict(calls[0].function.arguments or {})), ""


def run(spec, tools, today, show_fails):
    model, _, flag = spec.partition("+")
    think = True if flag == "think" else (False if model.startswith(("lfm3", "gemma4", "qwen3")) else None)
    generate.check_local(model)
    first_call(model, think, tools, "hello")   # load the model so the first question's time is not the load
    by_cat, fails, times = defaultdict(lambda: [0, 0]), [], []
    for cat, q, accept in QUESTIONS:
        t0 = time.perf_counter()
        try:
            call, said = first_call(model, think, tools, q)
        except Exception as e:   # a model that cannot take tools, or a bad tool-call format
            call, said = None, f"error: {type(e).__name__}: {e}"[:120]
        times.append(time.perf_counter() - t0)
        got = outcome_of(call, today)
        ok = got in {resolve(a, today) for a in accept}
        by_cat[cat][0] += ok
        by_cat[cat][1] += 1
        if not ok:
            fails.append((cat, q, call, got, said))
    right = sum(v[0] for v in by_cat.values())
    cats = "  ".join(f"{c} {v[0]}/{v[1]}" for c, v in by_cat.items())
    times.sort()
    print(f"\n{spec:18} {right}/{len(QUESTIONS)} right   median {times[len(times) // 2]:.1f} s, "
          f"slowest {times[-1]:.1f} s per question\n    {cats}")
    if show_fails:
        for cat, q, call, got, said in fails:
            print(f"    x [{cat}] {q}\n        called {call}\n        -> {got}" + (f"  said: {said!r}" if said else ""))
    return right


def chat_outcome(r):
    """chat.route()'s result in the forms resolve() gives."""
    if r[0] in ("day", "period"):
        return ("day", r[1].isoformat(), r[2])
    if r[0] in ("last", "first"):
        return ("mention", frozenset(mcp_server.keyword_stems(r[1])), r[0] == "first")
    if r[0] == "did":
        span = r[2] if len(r) > 2 else None
        return ("did", frozenset(mcp_server.keyword_stems(r[1])), span and (span[0].isoformat(), span[1]))
    if r[0] in ("count", "when"):
        form = ("list" if r[0] == "count" else "when", frozenset(mcp_server.keyword_stems(r[1])))
        return form if len(r) == 2 else form + ((r[2][0].isoformat(), r[2][1]),)
    return ALL


def run_chat(model, today, show_fails):
    """Score chat.route (date rules, then a schema-forced model for last/first/count) on the same questions."""
    from journal_rag.app import chat
    generate.check_local(model)
    right, fails, times = 0, [], []
    for cat, q, accept in QUESTIONS:
        t0 = time.perf_counter()
        got = chat_outcome(chat.route(q, today, model)[0])
        times.append(time.perf_counter() - t0)
        ok = got in {resolve(a, today) for a in accept}
        right += ok
        if not ok:
            fails.append((cat, q, got))
    times.sort()
    print(f"\nchat.route {model:18} {right}/{len(QUESTIONS)} right   median {times[len(times) // 2]:.2f} s, "
          f"slowest {times[-1]:.1f} s per question")
    if show_fails:
        for cat, q, got in fails:
            print(f"    x [{cat}] {q}\n        -> {got}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_RUNS,
                    help="Ollama models; add +think to turn thinking on (default: off where a model has it)")
    ap.add_argument("--show-fails", action="store_true", help="print each wrong call")
    ap.add_argument("--chat", action="store_true", help="score chat.route (the terminal chat's routing) instead")
    ap.add_argument("--tools", nargs="+", help="offer only these tools (as oterm's per-chat tool switches would), "
                                               "e.g. ask_notes mentions_by_date; questions for the others then fail")
    args = ap.parse_args()
    today = date.today()
    if args.chat:
        for model in args.models:
            run_chat(model.partition("+")[0], today, args.show_fails)
        return
    tools = asyncio.run(tool_specs())
    if args.tools:
        tools = [t for t in tools if t["function"]["name"].removeprefix(PREFIX) in args.tools]
    print(f"{len(QUESTIONS)} questions, today {today} ({today.strftime('%A')}); tools: "
          + ", ".join(t["function"]["name"] for t in tools))
    for spec in args.models:
        run(spec, tools, today, args.show_fails)


if __name__ == "__main__":
    main()
