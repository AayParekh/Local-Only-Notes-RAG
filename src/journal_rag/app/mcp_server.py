"""mcp_server.py - search and ask your own notes from a local MCP client (spec §5.10).

    uv run python -m journal_rag.app.mcp_server --notes-dir ~/Notes --build   # first index (downloads bge-small once)
    uv run python -m journal_rag.app.mcp_server --dayone --build              # the same for Day One's entries
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.app.mcp_server --dayone     # serve over stdio (the client runs this)

Sources: --notes-dir, a folder of .md files (an Obsidian vault); or --dayone, Day One's entries read through Day One's
own MCP server (Settings > Labs; Mac only, see dayone.py). An MCP client starts the serve command itself; point its
server config at it (README). Tools:
    search_notes(query, k)   ranked passages with note id, title and score
    mentions_by_date(words)  notes holding a name or keyword, sorted by date
    read_note(note_id)       one whole note or entry
    ask_notes(question, day=, days=, last_time_of=, first_time_of=)
                             a short cited answer from the local answer model (config.yaml llm_model, via
                             Ollama), over all notes, the notes dated on a day or span, or the newest (or
                             oldest) entry naming a person, place or thing

Every call first brings the index up to date: notes changed, added or removed since the last call (a folder: by
modified time; Day One: a full fetch at most every 30 s, re-embedding only changed entries; see vault.py, dayone.py).
Settings come from config.yaml, so notes are searched with the configuration locked on the journal (§7); its paths
are not used. The index lives in ~/.cache/journal-rag/ unless --index-dir says otherwise.

Privacy: built for a client whose model runs on this laptop. Tool results hold note text, so a hosted client (Claude,
ChatGPT) would receive it; that is not supported (§5.10, decided 2026-12-02). Logs (stderr) hold counts and timings only.
"""
import argparse
import calendar
from datetime import date, timedelta
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import TypedDict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
import pandas as pd

from journal_rag.app.vault import cache_root, default_index_dir, FolderSource, Vault
from journal_rag.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_K = 30
MAX_NOTE_CHARS = 40_000   # ~10k tokens: more than a small local model's context holds alongside the chat
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
# Words a "when" question wraps around what it asks about; mentions_by_date ignores them if the client passes them.
STOP_WORDS = """a an the and or of to in on at for with about from by i me my mine we us our you he she they them his
her their it its is am are was were be been do does did have has had when what where who which how often ever last
first time times recent recently saw see seen met meet went go talked spoke mention mentioned""".split()


# KB:GOTCHA mcp>=2 sends structured output (and an output schema) only for typed returns such as TypedDict; a bare
# `-> dict` is sent as JSON text with no structured_content.
class Passage(TypedDict):
    rank: int
    note_id: str
    title: str
    date: str      # YYYY-MM-DD, or "" for an undated note
    score: float
    text: str


class Mention(TypedDict):
    note_id: str
    title: str
    date: str
    matched: list[str]   # which of the given words the note contains
    text: str            # the passage of the note that holds the most of the words


class Mentions(TypedDict):
    match: str     # "all words" (only notes holding every word), "some words" (none holds all), or "similar meaning"
    total: int     # notes matched, of which `results` are the first k
    others: int    # with "all words": notes holding only some of the words, not listed
    results: list[Mention]
    warning: str


class SearchResult(TypedDict):
    results: list[Passage]
    notes_indexed: int
    warning: str   # "" normally; set when the source could not be read and an older index answered


class Note(TypedDict):
    note_id: str
    title: str
    text: str
    truncated: bool


class Source(TypedDict):
    passage: int
    note_id: str
    title: str
    cited: bool


class Answer(TypedDict):
    answer: str
    prompt_tokens: int   # the answer model's, summed over its calls (0 when no model ran)
    reply_tokens: int
    seconds: float
    scope: str     # which notes were searched: all of them, the ones dated on a day, or one entry found by a word
    citation_check: str
    problems: list[str]
    sources: list[Source]
    warning: str


# KB:GOTCHA (2026-12-06) "If nothing relevant comes back, say the notes do not cover it" let e4b skip the tool and say
# so at once for fact-like questions ("When was Sam's birthday?"): 5/16 held-out questions called a tool; 16/16 now.
# KB:GOTCHA some clients never show these to their model (oterm: pydantic-ai, include_instructions off); such a client
# needs them in its own system prompt.
INSTRUCTIONS = """\
Tools over the user's own notes or journal entries, stored on this computer.
Call a tool for every question about the user's own life: people, places, events, plans, what they did or wrote.
Never answer those from general knowledge, even when a name is familiar (a museum, a city, a book): look it up.
- ask_notes: START HERE for every question about the notes. Pass the user's question as they asked it. It searches
  the notes and writes a short answer with [n] citations, checked against the passages (about 5-20 s). Give the user
  its answer as it is, then the titles of the cited sources (journal entry titles start with the entry's date). Do
  not add facts it did not give. With no date in mind ("when did I go to Riverside Gallery?", "what did I cook for
  Sam?"), pass only the question. With a date in mind, also pass ONE of:
    day: a date the user wrote, in their words: "what happened on March 15?" -> day="March 15"; "the week of
         June 2" -> day="June 2", days=7; "what did I do this past week?" -> day="this past week"; also
         "today", "yesterday", "last weekend", "last Tuesday", "3 days ago", "the past few days", "last month"
         ("what did I do today?" -> day="today"). Do not work out dates yourself:
         the tool does. An event is not a date: "what happened at Sam's birthday party?" or "on the trip to
         Lisbon" -> no day, just the question.
    last_time_of: for "the LAST time" or "when did I last": the person, place or thing. "What did I talk about
         the last time I saw Sam?" -> last_time_of="Sam"; "when did I last go climbing?" -> last_time_of="climbing".
    first_time_of: for "the FIRST time" or "when did I first": "when did I first meet Maya?" -> first_time_of="Maya".
    The answer then comes from that day's entry; `scope` names it and its date: give that date.
- mentions_by_date: only to list every date or count: "every time I saw Sam", "how often did I mention running?".
  Not for a last or first time (use ask_notes). Results are sorted by date, newest first; give each `date` as is.
- search_notes (if offered): when the user asks to see passages or quotes, or ask_notes found nothing and the user
  asks to look harder. It returns ranked passages; read_note gives a whole note by its note_id.
Dates: give each note's date exactly as its `date` field, title or scope says; never work a date out from the text.
Never answer before calling a tool: you cannot know what the notes hold until you look, even for a question
that sounds like a plain fact ("When is Sam's birthday?", "What is my best squat?", "Who is Leo?"). Answer only
from what the tools return; say the notes do not seem to cover it only after a tool returned nothing relevant.
Never claim a note says something it does not; quote it when exactness matters. If a result has a warning, tell the
user the notes may be out of date."""


MONTHS = {m: i for i, name in enumerate(calendar.month_name) if name
          for m in (name.lower(), name.lower()[:3], name.lower()[:4])}   # "sept" too


def parse_day(text, today):
    """A date from "2026-03-15", "15 March 2026", "Sunday, March 15th", "Mar 15" or "3/15" (US order). No year: the
    most recent such day on or before today. A weekday name is ignored (the tool returns the real one)."""
    s = text.strip().lower()
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    words = [w for w in re.split(r"[\s,./-]+", re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s)) if w]
    month = [MONTHS[w] for w in words if w in MONTHS]
    nums = [int(w) for w in words if w.isdigit()]
    year = next((n for n in nums if n > 31), None)
    nums = [n for n in nums if n <= 31]
    if month and nums:
        mo, d = month[0], nums[0]
    elif not month and len(nums) >= 2:
        mo, d = nums[0], nums[1]
    else:
        raise ValueError(f"could not read a date from {text!r}; give it as YYYY-MM-DD, e.g. 2026-03-15")
    if year is not None:
        return date(year, mo, d)
    for y in range(today.year, today.year - 8, -1):   # 8 years back reaches a Feb 29
        try:
            if (day := date(y, mo, d)) <= today:
                return day
        except ValueError:
            continue
    raise ValueError(f"no such date: {text!r}")


WEEKDAYS = {name.lower(): i for i, name in enumerate(calendar.day_name)}
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "few": 3, "couple": 2, "couple of": 2}


def relative_span(text, today):
    """(first day, number of days) for a date relative to today, else None. Read on the server, so the chat model
    passes the user's words ("this past week") and never does date arithmetic.
      today, yesterday, N days ago          one day
      this past week, past N days / weeks   the last 7 (N, 7N up to 31) days, today included
      this week / last week, N weeks ago    calendar weeks, Monday to Sunday (this week: Monday to today)
      this / last weekend                   the most recent Saturday and Sunday (last: the one before this one)
      Tuesday / last Tuesday                the most recent Tuesday on or before today / before today
      this month / last month, past month   calendar months / the last 30 days"""
    s = re.sub(r"\s+", " ", re.sub(r"^(on|in|during|over|from|for) ", "", text.strip().lower().rstrip("?.!")))
    s = re.sub(r"^the ", "", s)
    num = r"(\d+|a|an|one|two|three|four|five|six|seven|few|couple(?: of)?)"
    n = lambda w: int(w) if w.isdigit() else NUMBER_WORDS[w]   # noqa: E731
    monday = today - timedelta(days=today.weekday())
    if s == "today":
        return today, 1
    if s == "yesterday":
        return today - timedelta(days=1), 1
    if s == "day before yesterday":
        return today - timedelta(days=2), 1
    if m := re.fullmatch(num + r" days? ago", s):
        return today - timedelta(days=n(m[1])), 1
    if s in ("past week", "this past week", "last 7 days", "past 7 days", "last seven days", "past seven days"):
        return today - timedelta(days=6), 7
    if m := re.fullmatch(r"(?:this )?(?:past|last) " + num + r" days", s):
        k = min(n(m[1]), 31)
        return today - timedelta(days=k - 1), k
    if m := re.fullmatch(r"(?:this )?(?:past|last) " + num + r" weeks", s):
        k = min(7 * n(m[1]), 31)
        return today - timedelta(days=k - 1), k
    if s == "this week":
        return monday, today.weekday() + 1
    if s in ("last week", "previous week"):
        return monday - timedelta(days=7), 7
    if m := re.fullmatch(num + r" weeks? ago", s):
        return monday - timedelta(days=7 * n(m[1])), 7
    if s in ("this weekend", "weekend", "last weekend", "past weekend", "this past weekend"):
        saturday = today - timedelta(days=(today.weekday() - 5) % 7)   # most recent Saturday, today included
        if s == "last weekend" and today.weekday() >= 5:
            saturday -= timedelta(days=7)   # said on a weekend: the one before
        return saturday, 2
    if m := re.fullmatch(r"(last |this past |past |this )?(" + "|".join(WEEKDAYS) + ")", s):
        back = (today.weekday() - WEEKDAYS[m[2]]) % 7
        if back == 0 and m[1] in ("last ", "this past ", "past "):
            back = 7
        return today - timedelta(days=back), 1
    if s == "this month":
        return today.replace(day=1), today.day
    if s in ("last month", "previous month"):
        end = today.replace(day=1) - timedelta(days=1)
        return end.replace(day=1), end.day
    if s in ("past month", "this past month", "last 30 days", "past 30 days"):
        return today - timedelta(days=29), 30
    return None


def parse_span(text, today, days=1):
    """(first day, number of days) from a calendar date (parse_day, covering `days`) or a relative one, which sets its
    own length. Raises ValueError for anything else (an event such as "Sam's birthday")."""
    try:
        return parse_day(text, today), days
    except ValueError:
        span = relative_span(text, today)
        if span is None:
            raise
        return span


def keyword_stems(words):
    """{stem: the word as given} for the words mentions_by_date matches on: stemmed, question words dropped."""
    from journal_rag.core.search import tokenize
    stop = {s for w in STOP_WORDS for s in tokenize(w, True)}
    given = {}
    for w in tokenize(words, False):
        stem = tokenize(w, True)[0]
        if stem not in stop and len(w) > 1:   # "Sam's" -> "sam" and "s": the stray "s" is not a keyword
            given.setdefault(stem, w)
    return given


def edit_distance(a, b):
    """Edits (insert, delete, substitute, swap two neighbours) that turn a into b."""
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


def near_name(given, word):
    """True when `word` (a name from the notes) may be `given` spelt another way, both lowercase: one starts with the
    other, the shorter at least 3 letters ("sam", "samantha"), or a typo apart (1 edit from 5 letters, 2 from 8)."""
    short, longer = sorted((given, word), key=len)
    if len(short) >= 3 and longer.startswith(short):
        return True
    allowed = 2 if len(short) >= 8 else 1 if len(short) >= 5 else 0
    return allowed > 0 and len(longer) - len(short) <= allowed and edit_distance(given, word) <= allowed


NAME_WORD = re.compile(r"[A-Za-z]{3,}")   # ASCII, like search.TOKEN, so a name's stem is one search token


def forget_search_caches(chunks):
    """Drop search.py's cached word tables for this chunk table (they are keyed by id(chunks))."""
    # KB:GOTCHA ask_notes passes search a temporary subset of the index; once freed, its id can be reused by another
    # table, which would then get the subset's cached tables. So entries for a subset are dropped before and after.
    search = sys.modules.get("journal_rag.core.search")
    if search is None:
        return
    cid = id(chunks)
    search._rare_cache.pop(cid, None)
    for key in [k for k in search._bm25_cache if k[0] == cid]:
        del search._bm25_cache[key]


LOG = True   # chat.py turns the server's progress lines off


def log(msg):
    if not LOG:
        return
    # KB:PRIVACY (§2, §5.10) stderr gets counts and timings only: never a query, a title or note text.
    print(f"[journal-rag] {msg}", file=sys.stderr, flush=True)


class Notes:
    """The vault plus the embedder, loaded on first use. model / embed_docs / tok are for tests (no model loads)."""

    def __init__(self, source, index_dir, cfg, model=None, embed_docs=None, tok=None):
        self.cfg, self._model, self._embed_override = cfg, model, embed_docs
        self.lock = threading.Lock()   # tools run in worker threads; one call at a time (one answer model anyway)
        self.vault = Vault(source, index_dir, cfg, self._embed_docs, tok)
        self._tokens = None   # mentions_by_date's word sets; reset whenever the index changes
        self._names = None    # and the notes' names (see _name_words)

    def model(self):
        if self._model is None:
            from journal_rag.core.embed import (
                load_model,  # lazy: torch and the model load only when first needed
            )
            t0 = time.perf_counter()
            self._model = load_model(self.cfg)
            log(f"embedder loaded in {time.perf_counter() - t0:.1f} s")
        return self._model

    def _embed_docs(self, texts):
        if self._embed_override:
            return self._embed_override(texts)
        from journal_rag.core.embed import embed_documents
        return embed_documents(self.model(), self.cfg["embed_model"], texts)

    def refresh(self):
        t0 = time.perf_counter()
        stats = self.vault.refresh()
        if stats["changed"] or stats["removed"]:
            self._tokens = self._names = None
            log(f"index updated in {time.perf_counter() - t0:.1f} s: {stats['changed']} notes changed, "
                f"{stats['removed']} removed, {stats['embedded']} chunks embedded; "
                f"{stats['notes']} notes, {stats['chunks']} chunks")
        if stats["stale"]:
            log(f"source not read, answering from the saved index: {stats['stale']}")
        if not stats["chunks"]:
            raise ToolError("no notes indexed" + (f": {stats['stale']}" if stats["stale"] else
                                                  ": the source has no readable notes"))
        return stats

    def titled(self, words):
        """[(note_id, date, title)] for the notes whose TITLE holds every keyword of `words`, newest first (undated
        last, by id). Titles are the owner's own summaries ("Date with Sam", a Day One entry's first heading)."""
        # KB:DECISION (2026-12-06) counting by title first: "how many dates did I go on with <person>" counted every
        # entry mentioning the person; the entries titled for a date with them were the answer the owner expected.
        from journal_rag.core.search import tokenize
        given = set(keyword_stems(words))
        if not given:
            return []
        first = self.vault.chunks.groupby("note_id", sort=False)[["title", "date"]].first()
        hits = [(n, row["date"], row["title"]) for n, row in first.iterrows()
                if given <= set(tokenize(row["title"], True))]
        return sorted((h for h in hits if h[1]), key=lambda h: h[1], reverse=True) + sorted(h for h in hits if not h[1])

    def _token_sets(self):
        """Stemmed word set of each chunk (title included), built once per index version."""
        if self._tokens is None:
            from journal_rag.core.search import tokenize
            self._tokens = [set(tokenize(t, True)) for t in self.vault.chunks["embed_text"]]
        return self._tokens

    def _name_words(self):
        """{lowercase word: its stem} for the words the notes only ever write capitalised: names, in practice."""
        # KB:LIMIT a name the notes also write in lowercase ("Rose", "rose"; a journal typed without capitals) is
        # not a name here, so it gets no spelling match; a common word seen only at sentence starts slips in.
        if self._names is None:
            from journal_rag.core.search import tokenize
            upper, lower = set(), set()
            for t in self.vault.chunks["embed_text"]:
                for w in NAME_WORD.findall(t):
                    (upper if w[0].isupper() else lower).add(w.lower())
            self._names = {w: tokenize(w, True)[0] for w in upper - lower}
        return self._names

    def mentions(self, words, oldest_first, k):
        """(match kind, notes matched, [(chunk index, matched words)] for the first k notes by date)."""
        # KB:DECISION (§5.10) a note matches if it holds ANY of the words, not all: "Sam Lee" must find the newest
        # entry even if it only says "Sam". Each result lists its matched words so the client can judge.
        from journal_rag.core.search import search
        given = keyword_stems(words)
        if not given:
            raise ToolError("give a name, place or keyword, e.g. 'Sam' or 'climbing'")
        c = self.vault.chunks
        tokens = self._token_sets()
        alias = {s: s for s in given}   # a stem in the notes -> the given stem it stands for
        shown = dict(given)             # a stem in the notes -> how it is listed in `matched`
        # KB:DECISION (2026-12-10) a given word no note holds exactly also matches the notes' names spelt like it
        # (near_name: "Sam" finds "Samantha", "Priya" finds "Pryia"), shown as "samantha (for sam)". Only for words
        # with no exact match, so "Sam" does not also pull in "Samuel" when the notes say "Sam". Not evaluated.
        missing = {s for s in given if not any(s in toks for toks in tokens)}
        for w, stem in self._name_words().items() if missing else ():
            for s in missing:
                if stem not in alias and near_name(given[s], w):
                    alias[stem], shown[stem] = s, f"{w} (for {given[s]})"
        best, found = {}, {}   # note_id -> (words matched in its best chunk, chunk index); -> all words matched
        seen = {}              # note_id -> the note stems that matched, for `matched`
        for i, toks in enumerate(tokens):
            hit_stems = toks.intersection(alias)
            if hit_stems:
                hit = {alias[t] for t in hit_stems}
                nid = c.at[i, "note_id"]
                found.setdefault(nid, set()).update(hit)
                seen.setdefault(nid, set()).update(hit_stems)
                if nid not in best or len(hit) > best[nid][0]:
                    best[nid] = (len(hit), i)
        # KB:DECISION (2026-12-06) when some notes hold EVERY given word, only those are returned: listed with notes
        # holding one word ("riverside", "gallery"), e4b reported those too and missed the one Riverside Gallery entry. The
        # count of the others is returned so the client can search one word on its own ("Sam" without "Lee").
        complete = {n for n in best if len(found[n]) == len(given)}
        others = len(best) - len(complete) if complete else 0
        match = "all words" if complete else "some words"
        if complete:
            best = {n: best[n] for n in complete}
        if not best:   # nothing mentions the words: fall back to meaning, still sorted by date
            match = "similar meaning"
            hits = search(words, self.cfg, self.model(), c, self.vault.vecs, top_k=k, collapse=True)
            best = {c.at[i, "note_id"]: (0, i) for i, _ in hits}
        dated = sorted((n for n in best if c.at[best[n][1], "date"]),
                       key=lambda n: c.at[best[n][1], "date"], reverse=not oldest_first)
        order = dated + sorted(n for n in best if not c.at[best[n][1], "date"])   # undated last, by id
        order.sort(key=lambda n: -len(found.get(n, ())))   # some words: the most words first; stable keeps dates
        return match, len(best), others, [(best[n][1], sorted(shown[s] for s in seen.get(n, ()))) for n in order[:k]]

    def answer(self, question, span=None, target="", oldest=False, warn="", scope=None, ids=None, undated=False,
               on_scope=None):
        """The locked pipeline's answer (an Answer dict), over all notes, the notes dated in `span` (first day,
        number of days; `undated` adds the undated notes), the entries of the last (oldest: first) day mentioning
        `target`, or the notes `ids` (described by `scope`). on_scope(scope) is called once the notes are chosen,
        before the answer model runs. Call under self.lock, after refresh(). Raises AnswerFailed when the answer
        model cannot run."""
        from journal_rag.core.generate import answer_question
        # KB:DECISION (§5.10, 2026-12-06) a question with a date in mind is the locked pipeline with one step before
        # it: pick the notes by date (a day, or the last/first entry naming something), then search and answer only
        # within them. Not evaluated on the journal: its question set has no date questions.
        v = self.vault
        scope = scope or "all notes"
        prompt_question = None   # the question as the answer model sees it, if not as asked
        nothing = {"citation_check": "none", "problems": [], "sources": [], "passages": [], "label": "", "warning": warn,
                   "prompt_tokens": 0,
                   "reply_tokens": 0, "seconds": 0.0}
        if ids is not None:
            ids = list(ids)
        elif span is not None:
            start, days = span
            end, inside, nearest = self.on_date(start, days, undated)
            when = start.isoformat() + (f" to {end}" if end != start.isoformat() else "")
            scope = f"notes dated {when}" + (f" ({start.strftime('%A')})" if days == 1 else "") + \
                (", and undated notes" if undated else "")
            if not len(inside):
                near = " and ".join(nearest) or "none"
                return {"answer": f"No notes are dated {when}. The nearest dates with notes: {near}.",
                        "scope": scope, **nothing}
            ids = list(inside.index)
            # KB:GOTCHA (2026-12-10) passages carry no dates, so "what happened last Monday?" over that Monday's notes
            # got NOT FOUND: nothing in them says Monday. The answer prompt's question names the date the notes were
            # picked by (search and the router still get the question as asked).
            day = f"{start.strftime('%A')} {when}" if days == 1 else when
            prompt_question = (f"{question}\n(The notes searched are the ones dated {day}, the date this question is "
                               f"about; every passage below comes from them"
                               + (" or from an undated note" if undated else "") + ".)")
        elif target:
            picked = self.time_of(target, oldest)
            if picked is None:
                # KB:DECISION (2026-12-10) no note holds the target's words ("Samantha" for "Sam", a misspelling, "my
                # sister" for her name): search all notes by meaning, not "no note mentions it"; the scope says so.
                scope = f"all notes (none mentions {target!r} word for word, so not the {'first' if oldest else 'last'} time by date)"
            else:
                ids, when, matched = picked
                scope = (f"the {'first' if oldest else 'last'} time: {len(ids)} note{'s' if len(ids) > 1 else ''} "
                         f"dated {when or 'undated'} mentioning {target!r} (matched {', '.join(matched)}): "
                         + "; ".join(v.chunks.loc[v.chunks["note_id"] == n, "title"].iloc[0] for n in ids))
        if on_scope:
            on_scope(scope)
        chunks, vecs = v.chunks, v.vecs
        if ids is not None:
            keep = chunks["note_id"].isin(ids).to_numpy()
            chunks, vecs = chunks[keep].reset_index(drop=True), vecs[keep]
        try:
            if ids is not None:
                forget_search_caches(chunks)   # a stale entry for a freed table could share this id
            dated = {"prompt_question": prompt_question} if prompt_question else {}
            text, _, passages, problems, label, stats = answer_question(question, self.cfg, self.model(), chunks, vecs,
                                                                        **dated)
        except SystemExit as e:   # generate.check_local exits on a cloud, remote or missing model
            raise AnswerFailed(f"answer model refused: {e}") from None
        except Exception as e:    # Ollama not running, model not pulled, timeout
            raise AnswerFailed(f"local answer model failed ({type(e).__name__}): {e}. "
                               f"Is Ollama running with {self.cfg['llm_model']} pulled?") from None
        finally:
            if ids is not None:
                forget_search_caches(chunks)
        titles = dict(zip(v.chunks["note_id"], v.chunks["title"]))
        cited = {int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text) for n in group.split(",")}
        sources = [{"passage": n, "note_id": nid, "title": titles.get(nid, ""), "cited": n in cited}
                   for n, nid in enumerate(stats["notes"], 1)]
        log(f"answer: {len(sources)} passages from {len(ids) if ids is not None else 'all'} notes, "
            f"citations {'ok' if not problems else 'flagged'}, {stats['wall_s']:.1f} s")
        return {"answer": text, "scope": scope, "citation_check": "passed" if not problems else "flagged",
                "problems": problems, "sources": sources, "warning": warn,
                # the passage texts as numbered for the answer model; chat.py shows them, the MCP tool drops them
                "passages": list(passages), "label": label or "",
                "prompt_tokens": int(stats.get("prompt_tokens") or 0), "reply_tokens": int(stats.get("reply_tokens") or 0),
                "seconds": round(float(stats.get("wall_s") or 0), 2)}

    def time_of(self, words, oldest):
        """(note ids, their date, matched words) for the last (or first) time the words are mentioned, else None.
        Deterministic: keywords -> notes holding all of them (else the most) -> sorted by date -> newest (oldest)."""
        # KB:DECISION (2026-12-06) every matching note on that date, not one: a day can have several entries, and
        # which of them came first in the index is arbitrary.
        match, _, _, picks = self.mentions(words, oldest, MAX_K)
        if match == "similar meaning":
            return None
        c = self.vault.chunks
        i0, matched = picks[0]
        when = c.at[i0, "date"]
        if not when:
            return [c.at[i0, "note_id"]], "", matched
        return [c.at[i, "note_id"] for i, m in picks if c.at[i, "date"] == when and m == matched], when, matched

    def on_date(self, start, days, undated=False):
        """(end, notes dated start .. start+days-1 oldest first (then the undated ones if `undated`), nearest dated
        notes before/after when none are dated in the range)."""
        end = (start + timedelta(days=days - 1)).isoformat()
        every = self.vault.chunks.groupby("note_id", sort=False)[["title", "date"]].first()
        first = every[every["date"] != ""].sort_values("date")
        inside = first[(first["date"] >= start.isoformat()) & (first["date"] <= end)]
        if undated:   # a month or year: undated notes (a folder's "Books 2025") may be about it too
            inside = pd.concat([inside, every[every["date"] == ""]])
        nearest = []
        if not len(inside):
            before = first[first["date"] < start.isoformat()]["date"]
            after = first[first["date"] > end]["date"]
            nearest = ([before.iloc[-1]] if len(before) else []) + ([after.iloc[0]] if len(after) else [])
        return end, inside, nearest

    def note_text(self, note_id):
        """The note's full text from its source, else rebuilt from its indexed chunks (source not readable now)."""
        text = self.vault.note_text(note_id)
        if text is None and note_id in self.vault.stamps and note_id not in self.vault.rejects:
            from journal_rag.core.generate import join_chunks
            c = self.vault.chunks
            rows = c[c["note_id"] == note_id]
            order = rows["chunk_id"].map(lambda s: int(s.rsplit("#", 1)[1]))
            text = join_chunks(rows.assign(_n=order).sort_values("_n")["text"].tolist()) if len(rows) else None
        return text


class AnswerFailed(Exception):
    """The local answer model could not run (refused as not local, Ollama down, model missing)."""


def warning(stats):
    return f"the notes could not be re-read, so results may be out of date ({stats['stale']})" if stats["stale"] else ""


TOOLS = ["ask_notes", "mentions_by_date", "search_notes", "read_note"]
# KB:DECISION (2026-12-06, tool_route_eval) a chat offers only ask_notes and mentions_by_date by default: with all four
# tools gemma4:e4b routed 35/44 made-up questions right and sent plain questions to search_notes, skipping the locked
# pipeline; with these two, 42/44. --tools all offers the rest (search_notes, read_note) again.
CHAT_TOOLS = ["ask_notes", "mentions_by_date"]


def build_server(notes, tools=None):
    """The MCP server; `tools` limits which are offered (default all of TOOLS)."""
    server = MCPServer("notes", instructions=INSTRUCTIONS, log_level="WARNING")   # INFO logs every Ollama request

    @server.tool(annotations=READ_ONLY)
    def search_notes(query: str, k: int = 10) -> SearchResult:
        """Search the user's notes. Returns up to k passages (default 10, max 30), best first, each with note_id,
        title, score and text. Scores compare passages within one search only."""
        from journal_rag.core.generate import clean_links
        from journal_rag.core.search import search
        with notes.lock:
            t0 = time.perf_counter()
            stats = notes.refresh()
            v = notes.vault
            hits = search(query, notes.cfg, notes.model(), v.chunks, v.vecs, top_k=max(1, min(int(k), MAX_K)),
                          collapse=False)
            # KB:DECISION (§7 stage 5, v5) passages go out with links cleaned, as the answer model gets them.
            results = [{"rank": r, "note_id": v.chunks.at[i, "note_id"], "title": v.chunks.at[i, "title"],
                        "date": v.chunks.at[i, "date"], "score": round(s, 3),
                        "text": clean_links(v.chunks.at[i, "text"])}
                       for r, (i, s) in enumerate(hits, 1)]
            log(f"search_notes: {len(results)} passages in {time.perf_counter() - t0:.1f} s")
            return {"results": results, "notes_indexed": stats["notes"], "warning": warning(stats)}

    @server.tool(annotations=READ_ONLY)
    def mentions_by_date(words: str, oldest_first: bool = False, k: int = 10) -> Mentions:
        """Every note that mentions a name, place or keyword, sorted by date (newest first unless oldest_first): to
        list every date or count ("how often ..."). For the last or first time, use ask_notes with last_time_of or
        first_time_of instead. `words`: just the name or keyword, e.g.
        "Sam" or "climbing". Returns the match kind, how many notes matched, and the first k (max 30)."""
        from journal_rag.core.generate import clean_links
        with notes.lock:
            t0 = time.perf_counter()
            stats = notes.refresh()
            match, total, others, picks = notes.mentions(words, oldest_first, max(1, min(int(k), MAX_K)))
            c = notes.vault.chunks
            results = [{"note_id": c.at[i, "note_id"], "title": c.at[i, "title"], "date": c.at[i, "date"],
                        "matched": matched, "text": clean_links(c.at[i, "text"])} for i, matched in picks]
            log(f"mentions_by_date: {total} notes ({match}) in {time.perf_counter() - t0:.1f} s")
            return {"match": match, "total": total, "others": others, "results": results,
                    "warning": warning(stats)}

    @server.tool(annotations=READ_ONLY)
    def read_note(note_id: str) -> Note:
        """The full text of one note or entry, by the note_id search_notes returned. Text longer than
        40,000 characters is cut; `truncated` says whether it was."""
        with notes.lock:
            notes.refresh()
            text = notes.note_text(note_id)
            if text is None:
                raise ToolError(f"no indexed note with id {note_id!r}; use a note_id from search_notes")
            title = notes.vault.chunks.loc[notes.vault.chunks["note_id"] == note_id, "title"]
            cut = len(text) > MAX_NOTE_CHARS
            log(f"read_note: {len(text)} chars" + (" (cut)" if cut else ""))
            return {"note_id": note_id, "title": title.iloc[0] if len(title) else Path(note_id).stem,
                    "text": text[:MAX_NOTE_CHARS], "truncated": cut}

    # KB:DECISION today's date goes into ask_notes' description when the server starts, since INSTRUCTIONS
    # are fixed text; relative days are still worked out at call time (parse_span), so a chat left open past
    # midnight stays right.
    today = date.today()
    ask_description = (
        "A short answer from the user's notes, written by a local model, citing passages as [n]. Searches all "
        "notes, or only: the notes dated on `day`; the latest entry naming `last_time_of` (a person, place or "
        "thing, for \"the last time I...\"); or the earliest entry naming `first_time_of` (for \"the first time "
        "I...\"). `day`: a calendar date (\"March 15\", \"2026-03-15\"; no year = the most "
        "recent) with `days` to cover a span (max 31), or the user's own words for a relative one, passed as they "
        "are: \"yesterday\", \"this past week\", \"last weekend\", \"last Tuesday\", \"3 days ago\", \"last month\". "
        f"Today is {today.strftime('%A')}, {today.isoformat()}. Returns the answer, which notes were searched "
        "(scope, with their dates), the citation check, and the sources.")

    @server.tool(annotations=READ_ONLY, description=ask_description)
    def ask_notes(question: str, day: str = "", days: int = 1, last_time_of: str = "",
                  first_time_of: str = "") -> Answer:
        with notes.lock:
            refreshed = notes.refresh()
            scope = None
            try:
                span = parse_span(day, date.today(), max(1, min(int(days), 31))) if day.strip() else None
            except ValueError:
                # KB:DECISION the chat model passed an event as `day` ("a birthday", "the trip"): search all notes, as
                # if no day were given, rather than fail; the event's words are in the question anyway.
                span, scope = None, f"all notes ({day!r} is not a calendar date)"
            oldest = not last_time_of.strip()
            target = (first_time_of if oldest else last_time_of).strip()
            try:
                a = notes.answer(question, span, target, oldest, warning(refreshed), scope)
                a.pop("passages")   # not in Answer: the client already gets the answer and its sources' titles
                a.pop("label")
                return a
            except AnswerFailed as e:
                raise ToolError(str(e)) from None

    for name in TOOLS:
        if tools is not None and name not in tools:
            server.remove_tool(name)
    return server


def load_server_config(index_dir):
    """config.yaml's locked settings with the journal's paths pointed at the index instead."""
    cfg = load_config(REPO_ROOT / "config.yaml")
    # KB:PRIVACY the journal's data paths are replaced, so nothing here reads or writes the journal's data folder.
    for key in ("data_root", "raw_dir", "processed_dir", "cache_dir", "questions_file"):
        cfg[key] = index_dir
    cfg["gold_context"] = False   # evaluation only
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--notes-dir", default=os.environ.get("NOTES_DIR"),
                     help="folder of .md notes, e.g. an Obsidian vault (or set NOTES_DIR)")
    src.add_argument("--dayone", nargs="?", const="app", metavar="CLI",
                     help="index Day One's entries through its MCP server (optionally the path to its `dayone` CLI)")
    ap.add_argument("--index-dir", help="where the index is kept (default ~/.cache/journal-rag/<source>)")
    ap.add_argument("--build", action="store_true", help="build or update the index, print counts, and exit")
    ap.add_argument("--tools", nargs="+", default=CHAT_TOOLS, metavar="TOOL",
                    help=f"tools to offer, or 'all' (default: {' '.join(CHAT_TOOLS)}; all: {' '.join(TOOLS)})")
    ap.add_argument("--answer-model", help="Ollama model for ask_notes (default: config.yaml llm_model). Use the "
                                           "chat client's model name so Ollama keeps one copy loaded")
    args = ap.parse_args()
    tools = None if "all" in args.tools else args.tools
    unknown = set(tools or []) - set(TOOLS)
    if unknown:
        ap.error(f"unknown tools: {', '.join(sorted(unknown))} (choose from {', '.join(TOOLS)})")

    if args.dayone:
        from journal_rag.app.dayone import APP_CLI, DayOneSource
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
        # KB:DECISION a copy of the locked model under another name (e.g. a Modelfile `FROM gemma4:e4b` that only sets
        # chat defaults) answers exactly as the locked one: generate.py sends temperature and num_ctx with every call.
        # Sharing the client's model name means Ollama loads it once instead of twice (16 GB laptop, §9).
        cfg["llm_model"] = args.answer_model

    if args.build:
        notes = Notes(source, index_dir, cfg)
        t0 = time.perf_counter()
        stats = notes.vault.refresh()
        print(f"index: {index_dir}")
        if stats["stale"]:
            print(f"SOURCE NOT READ, index unchanged: {stats['stale']}")
        print(f"notes {stats['notes']}, chunks {stats['chunks']}, unreadable or empty {stats['unreadable']}; "
              f"{stats['changed']} notes changed, {stats['removed']} removed, {stats['embedded']} chunks embedded "
              f"in {time.perf_counter() - t0:.1f} s")
        if getattr(source, "last_fetch", None):
            f = source.last_fetch
            print(f"Day One: {f['entries']} entries in {f['calls']} calls, {f['seconds']} s")
        return

    # KB:GOTCHA serving never downloads: a model missing from the Hugging Face cache fails here; run --build online once.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # KB:GOTCHA stdout is the protocol channel. mcp>=2 points fd 1 at stderr while it serves, so the pipeline's prints
    # (load_model, tqdm) cannot corrupt it; nothing may print before run() starts, so models load on the first call.
    notes = Notes(source, index_dir, cfg)
    log(f"serving over stdio; the saved index holds {notes.vault.chunks['note_id'].nunique()} notes")
    build_server(notes, tools).run("stdio")


if __name__ == "__main__":
    main()
