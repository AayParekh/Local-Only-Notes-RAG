"""mcp_server.py - search and ask your own notes from a local MCP client (spec §5.10).

    uv run python -m journal_rag.mcp_server --notes-dir ~/Notes --build   # first index (downloads bge-small once)
    uv run python -m journal_rag.mcp_server --dayone --build              # the same for Day One's entries
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.mcp_server --dayone     # serve over stdio (the client runs this)

Sources: --notes-dir, a folder of .md files (an Obsidian vault); or --dayone, Day One's entries read through Day One's
own MCP server (Settings > Labs; Mac only, see dayone.py). An MCP client starts the serve command itself; point its
server config at it (README). Tools:
    search_notes(query, k)   ranked passages with note id, title and score
    mentions_by_date(words)  notes holding a name or keyword, sorted by date
    notes_on_date(day, days) the notes dated on a day (or a few days), with their text
    read_note(note_id)       one whole note or entry
    ask_notes(question)      a short cited answer from the local answer model (config.yaml llm_model, via Ollama)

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

from journal_rag.config import load_config
from journal_rag.vault import cache_root, default_index_dir, FolderSource, Vault

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_K = 30
MAX_NOTE_CHARS = 40_000   # ~10k tokens: more than a small local model's context holds alongside the chat
MAX_DAY_NOTES, DAY_CHARS = 10, 6000   # notes_on_date: at most 10 notes, ~6000 characters of text between them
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


class DayEntry(TypedDict):
    note_id: str
    title: str
    date: str
    text: str
    truncated: bool   # cut to fit; read_note gives the whole entry


class OnDate(TypedDict):
    start: str     # YYYY-MM-DD, as understood from the given day
    end: str       # last day covered (inclusive)
    weekday: str   # of `start`, so a client can catch a misread date
    total: int     # notes dated in the range; `results` holds the first 10, oldest first
    results: list[DayEntry]
    nearest: list[str]   # when none: the closest dates that have notes, before and after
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
    citation_check: str
    problems: list[str]
    sources: list[Source]
    warning: str


# KB:GOTCHA oterm (pydantic-ai, include_instructions off) never shows these to its model; they are copied into
# ollama/gemma4-notes.Modelfile as SYSTEM (a test keeps them equal). Change both, then re-run `ollama create`.
INSTRUCTIONS = """\
Tools over the user's own notes or journal entries, stored on this computer.
Call a tool for every question about the user's own life: people, places, events, plans, what they did or wrote.
Never answer those from general knowledge, even when a name is familiar (a museum, a city, a book): look it up.
- search_notes: start here for any question about the notes. It returns ranked passages; answer from them and name
  the notes (title) you used. Journal entry titles start with the entry's date. Passages are short; if one is cut
  off, or the question asks for a whole list or everything about one topic, call read_note on its note_id.
- mentions_by_date: for questions about WHEN, such as "when did I go to Riverside Gallery?", "when did I last see
  Sam?", "the first time I went climbing", "how often did I mention running?". Pass only the name, place or keyword
  ("Riverside Gallery", "Sam", "climbing"), not the question. Results are sorted by date, newest first (oldest first
  with oldest_first=true, which is how to ask for a "first time"). With match "all words", every result names what
  was asked: answer with all of their dates ("when did I go") or with the first one ("last time", "first time"),
  and say what the entry says. Do not ask the user to choose between dates. With match "some words", no note holds
  every word: skip results that matched only a word that is not the person or thing asked about.
  Use it too for questions about WHAT happened at a last or first time, such as "what did I talk about the last
  time I saw Sam?": call mentions_by_date with just the name, then read_note on the first result's note_id, and
  answer from that whole entry. Do not use search_notes for these: it ranks by topic, not by date.
- notes_on_date: for a day or a span of days, such as "what happened on March 15?" or "what did I do the week of
  June 2?" (days=7). It returns the entries dated then, with their text, or the nearest dates that have entries.
- read_note: the full text of one note or entry, by its note_id.
Dates: give each note's date exactly as its `date` field says, one per note; never work a date out from the text.
- ask_notes: a short answer written by a separate local model, with [n] citations and a citation check. Slower
  (about 5-20 s). Use it when the user asks you to "ask my notes", or for a quick cited answer.
Answer only from what the tools return. If nothing relevant comes back, say the notes do not seem to cover it.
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


def log(msg):
    # KB:PRIVACY (§2, §5.10) stderr gets counts and timings only: never a query, a title or note text.
    print(f"[journal-rag] {msg}", file=sys.stderr, flush=True)


class Notes:
    """The vault plus the embedder, loaded on first use. model / embed_docs / tok are for tests (no model loads)."""

    def __init__(self, source, index_dir, cfg, model=None, embed_docs=None, tok=None):
        self.cfg, self._model, self._embed_override = cfg, model, embed_docs
        self.lock = threading.Lock()   # tools run in worker threads; one call at a time (one answer model anyway)
        self.vault = Vault(source, index_dir, cfg, self._embed_docs, tok)
        self._tokens = None   # mentions_by_date's word sets; reset whenever the index changes

    def model(self):
        if self._model is None:
            from journal_rag.embed import (
                load_model,  # lazy: torch and the model load only when first needed
            )
            t0 = time.perf_counter()
            self._model = load_model(self.cfg)
            log(f"embedder loaded in {time.perf_counter() - t0:.1f} s")
        return self._model

    def _embed_docs(self, texts):
        if self._embed_override:
            return self._embed_override(texts)
        from journal_rag.embed import embed_documents
        return embed_documents(self.model(), self.cfg["embed_model"], texts)

    def refresh(self):
        t0 = time.perf_counter()
        stats = self.vault.refresh()
        if stats["changed"] or stats["removed"]:
            self._tokens = None
            log(f"index updated in {time.perf_counter() - t0:.1f} s: {stats['changed']} notes changed, "
                f"{stats['removed']} removed, {stats['embedded']} chunks embedded; "
                f"{stats['notes']} notes, {stats['chunks']} chunks")
        if stats["stale"]:
            log(f"source not read, answering from the saved index: {stats['stale']}")
        if not stats["chunks"]:
            raise ToolError("no notes indexed" + (f": {stats['stale']}" if stats["stale"] else
                                                  ": the source has no readable notes"))
        return stats

    def _token_sets(self):
        """Stemmed word set of each chunk (title included), built once per index version."""
        if self._tokens is None:
            from journal_rag.search import tokenize
            self._tokens = [set(tokenize(t, True)) for t in self.vault.chunks["embed_text"]]
        return self._tokens

    def mentions(self, words, oldest_first, k):
        """(match kind, notes matched, [(chunk index, matched words)] for the first k notes by date)."""
        # KB:DECISION (§5.10) a note matches if it holds ANY of the words, not all: "Sam Lee" must find the newest
        # entry even if it only says "Sam". Each result lists its matched words so the client can judge.
        # KB:LIMIT exact words after stemming: "Samantha" does not match "Sam"; a misspelling does not match.
        from journal_rag.search import search, tokenize
        stop = {s for w in STOP_WORDS for s in tokenize(w, True)}
        given = {}   # stem -> the word as given
        for w in tokenize(words, False):
            stem = tokenize(w, True)[0]
            if stem not in stop:
                given.setdefault(stem, w)
        if not given:
            raise ToolError("give a name, place or keyword, e.g. 'Sam' or 'climbing'")
        c = self.vault.chunks
        best, found = {}, {}   # note_id -> (words matched in its best chunk, chunk index); -> all words matched
        for i, toks in enumerate(self._token_sets()):
            hit = toks.intersection(given)
            if hit:
                nid = c.at[i, "note_id"]
                found.setdefault(nid, set()).update(hit)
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
        order = dated + [n for n in best if not c.at[best[n][1], "date"]]   # undated last
        order.sort(key=lambda n: -len(found.get(n, ())))   # some words: the most words first; stable keeps dates
        return match, len(best), others, [(best[n][1], sorted(given[s] for s in found.get(n, ()))) for n in order[:k]]

    def on_date(self, start, days):
        """(notes dated start .. start+days-1, oldest first; nearest dated notes before/after when there are none)."""
        end = (start + timedelta(days=days - 1)).isoformat()
        first = self.vault.chunks.groupby("note_id", sort=False)[["title", "date"]].first()
        first = first[first["date"] != ""].sort_values("date")
        inside = first[(first["date"] >= start.isoformat()) & (first["date"] <= end)]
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
            from journal_rag.generate import join_chunks
            c = self.vault.chunks
            rows = c[c["note_id"] == note_id]
            order = rows["chunk_id"].map(lambda s: int(s.rsplit("#", 1)[1]))
            text = join_chunks(rows.assign(_n=order).sort_values("_n")["text"].tolist()) if len(rows) else None
        return text


def warning(stats):
    return f"the notes could not be re-read, so results may be out of date ({stats['stale']})" if stats["stale"] else ""


def build_server(notes):
    server = MCPServer("notes", instructions=INSTRUCTIONS, log_level="WARNING")   # INFO logs every Ollama request

    @server.tool(annotations=READ_ONLY)
    def search_notes(query: str, k: int = 10) -> SearchResult:
        """Search the user's notes. Returns up to k passages (default 10, max 30), best first, each with note_id,
        title, score and text. Scores compare passages within one search only."""
        from journal_rag.generate import clean_links
        from journal_rag.search import search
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
        """Notes that mention a name, place or keyword, sorted by date (newest first unless oldest_first). For
        "when did I last / first ..." and "how often ..." questions. `words`: just the name or keyword, e.g.
        "Sam" or "climbing". Returns the match kind, how many notes matched, and the first k (max 30)."""
        from journal_rag.generate import clean_links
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
    def notes_on_date(day: str, days: int = 1) -> OnDate:
        """The notes or journal entries written on a day, with their text: for "what happened on March 15?" or
        "what did I do last weekend?". `day`: a date such as "2026-03-15", "March 15" or "Sunday, March 15th" (no
        year means the most recent one); `days`: how many days from it to cover (default 1, max 31)."""
        from journal_rag.generate import clean_links
        try:
            start = parse_day(day, date.today())
        except ValueError as e:
            raise ToolError(str(e)) from None
        with notes.lock:
            stats = notes.refresh()
            end, inside, nearest = notes.on_date(start, max(1, min(int(days), 31)))
            picks = inside.head(MAX_DAY_NOTES)
            budget = max(1500, DAY_CHARS // max(1, len(picks)))   # KB:LIMIT fits e4b's 8192-token chat context
            results = []
            for nid, row in picks.iterrows():
                text = clean_links(notes.note_text(nid) or "")
                results.append({"note_id": nid, "title": row["title"], "date": row["date"], "text": text[:budget],
                                "truncated": len(text) > budget})
            log(f"notes_on_date: {len(inside)} notes")
            return {"start": start.isoformat(), "end": end, "weekday": start.strftime("%A"), "total": len(inside),
                    "results": results, "nearest": nearest, "warning": warning(stats)}

    @server.tool(annotations=READ_ONLY)
    def read_note(note_id: str) -> Note:
        """The full text of one note or entry, by the note_id search_notes returned."""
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

    @server.tool(annotations=READ_ONLY)
    def ask_notes(question: str) -> Answer:
        """A short answer from the user's notes, written by a local model, citing passages as [n]. Returns the
        answer, whether the citation check passed, and the note behind each passage number."""
        from journal_rag.generate import answer_question
        with notes.lock:
            refreshed = notes.refresh()
            v = notes.vault
            try:
                text, _, _, problems, label, stats = answer_question(question, notes.cfg, notes.model(), v.chunks,
                                                                     v.vecs)
            except SystemExit as e:   # generate.check_local exits on a cloud, remote or missing model
                raise ToolError(f"answer model refused: {e}") from None
            except Exception as e:    # Ollama not running, model not pulled, timeout
                raise ToolError(f"local answer model failed ({type(e).__name__}): {e}. "
                                f"Is Ollama running with {notes.cfg['llm_model']} pulled?") from None
            titles = dict(zip(v.chunks["note_id"], v.chunks["title"]))
            cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
            sources = [{"passage": n, "note_id": nid, "title": titles.get(nid, ""), "cited": n in cited}
                       for n, nid in enumerate(stats["notes"], 1)]
            log(f"ask_notes: {len(sources)} passages, citations {'ok' if not problems else 'flagged'}, "
                f"{stats['wall_s']:.1f} s")
            return {"answer": text, "citation_check": "passed" if not problems else "flagged",
                    "problems": problems, "sources": sources, "warning": warning(refreshed)}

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
    ap.add_argument("--answer-model", help="Ollama model for ask_notes (default: config.yaml llm_model). Use the "
                                           "chat client's model name so Ollama keeps one copy loaded")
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
    build_server(notes).run("stdio")


if __name__ == "__main__":
    main()
