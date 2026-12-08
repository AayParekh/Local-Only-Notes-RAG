"""dayone.py - Day One entries as a note source for the MCP server's index (spec §5.10).

Reads entries through Day One's own MCP server (`dayone mcp`, Day One > Settings > Labs) as dayone_probe.py found it
to work (2026-12-06, 436 entries in 2 journals): get_entries with no query pages newest first by `offset`, at most 50
per call; each entry has a unique `id`, its full text in `body`, the creation `date` (UTC) and its `timeZone`. A full
fetch took 0.4 s, so every sync fetches everything and the index re-embeds only entries whose text changed.

Only get_entries is called: never create_entry or update_entry.
"""
import asyncio
from datetime import datetime
import hashlib
import logging
import os
import re
import time
from zoneinfo import ZoneInfo

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from journal_rag.app.dayone_probe import APP_CLI, find_entries, parse, result_text
from journal_rag.app.vault import SourceUnavailable
from journal_rag.core.ingest import get_kind, get_title

PAGE = 50            # get_entries' maximum
MAX_PAGES = 2000     # 100,000 entries: stops a loop if offset were ever ignored
# KB:DECISION full fetch at most every 30 s: 0.4 s for 436 entries is cheap, but several tool calls in one chat turn
# need not repeat it. An entry written in the last 30 s may be missed until the next sync.
MIN_SYNC_INTERVAL_S = 30
# KB:LIMIT a guess, not checked on real entries: photos in `body` as markdown images pointing at dayone-moment:// ids.
# They are dropped from the indexed text (a long id dilutes the embedding); generation drops images anyway (clean_links).
MOMENT = re.compile(r"!\[[^\]]*\]\(dayone-moment:[^)]*\)[ \t]*\n?")
# KB:GOTCHA (2026-12-06) Day One's `body` is markdown with punctuation escaped (made-up example: "done\." for
# "done."). The escapes are dropped (CommonMark's escapable ASCII punctuation), so passages read as written and
# quotes copied from them match. The stamp hashes the cleaned text, so the next sync re-embeds the entries it changes.
ESCAPE = re.compile(r"\\([!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~])")


def unescape(body):
    return ESCAPE.sub(r"\1", body)

# KB:GOTCHA when `dayone mcp` exits it leaves an empty line on stdout, which the mcp client logs as a parse error with a
# traceback after every sync. Harmless; silenced here (real failures still raise).
logging.getLogger("mcp.client.stdio").setLevel(logging.CRITICAL)


def entry_day(entry):
    """The entry's date in its own time zone ("2026-11-12"), UTC if the zone is unknown, "" if it has none."""
    try:
        when = datetime.fromisoformat(str(entry.get("date", "")).replace("Z", "+00:00"))
    except ValueError:
        return ""
    try:
        return when.astimezone(ZoneInfo(entry["timeZone"])).date().isoformat()
    except (KeyError, TypeError, ValueError):   # no zone, or ZoneInfoNotFoundError (a KeyError)
        return when.date().isoformat()


def entry_title(entry):
    """The entry's local date, plus its first-line heading if it has one: "2026-11-12" or "2026-11-12 · Trip"."""
    heading = get_title(unescape(entry.get("body") or ""), "")
    return " · ".join(x for x in (entry_day(entry), heading) if x) or "Day One entry"


def entry_note(entry):
    """(note row, None) or (None, reason), like ingest.read_note_file, plus the entry's local `date`."""
    text = unescape(MOMENT.sub("", entry.get("body") or ""))
    if not text.strip():
        return None, "empty"
    return {"note_id": str(entry["id"]), "title": entry_title(entry), "text": text, "kind": get_kind(text),
            "date": entry_day(entry)}, None


class DayOneSource:
    """Day One's entries, fetched through `dayone mcp`. scan() fetches (at most every MIN_SYNC_INTERVAL_S)."""

    def __init__(self, command=APP_CLI, args=("mcp",), min_interval_s=MIN_SYNC_INTERVAL_S, env=None):
        self.command, self.args, self.min_interval_s, self.env = command, list(args), min_interval_s, env
        self.key = "dayone"
        self._notes, self._stamps, self._fetched_at = {}, None, 0.0
        self.last_fetch = {}   # counts and seconds of the last fetch, for logs

    def scan(self):
        """{entry id: hash of its indexed title and text}. Raises SourceUnavailable when Day One cannot be read."""
        if self._stamps is not None and time.monotonic() - self._fetched_at < self.min_interval_s:
            return self._stamps
        t0 = time.perf_counter()
        try:
            entries, calls = asyncio.run(self._fetch())
        except SourceUnavailable:
            raise
        except Exception as e:   # not installed, password lock on, MCP turned off: the server will not start
            raise SourceUnavailable(f"Day One's MCP server could not be read ({type(e).__name__}: {e})") from None
        notes, stamps = {}, {}
        for e in entries:
            if "id" not in e:
                continue
            note, reason = entry_note(e)
            nid = str(e["id"])
            notes[nid] = (note, reason)
            text = f"{note['title']}\n{note['text']}" if note else ""
            stamps[nid] = hashlib.sha256(text.encode()).hexdigest()[:16]
        self._notes, self._stamps, self._fetched_at = notes, stamps, time.monotonic()
        self.last_fetch = {"entries": len(stamps), "calls": calls, "seconds": round(time.perf_counter() - t0, 2)}
        return stamps

    async def _fetch(self):
        """Every entry, newest first, deduplicated by id. An entry written mid-fetch shifts the pages by one: it is
        then seen twice (deduplicated) and none is skipped; one deleted mid-fetch can hide another until next sync."""
        params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
        entries, seen, calls = [], set(), 0
        with open(os.devnull, "w") as quiet:   # Day One logs every call to stderr; its own log file keeps them
            async with Client(stdio_client(params, errlog=quiet)) as c:
                for page in range(MAX_PAGES):
                    r = await c.call_tool("get_entries", {"limit": PAGE, "offset": page * PAGE},
                                          read_timeout_seconds=60)
                    calls += 1
                    if r.is_error:
                        raise SourceUnavailable(f"Day One get_entries failed: {result_text(r)[:200]}")
                    data = parse(r)
                    batch = find_entries(data) if data is not None else []
                    if data is None:
                        raise SourceUnavailable("Day One get_entries did not return JSON")
                    fresh = [e for e in batch if str(e.get("id")) not in seen]
                    seen.update(str(e.get("id")) for e in fresh)
                    entries.extend(fresh)
                    if len(batch) < PAGE or not fresh:
                        break
        return entries, calls

    def read(self, note_id):
        return self._notes[note_id]

    def text(self, note_id):
        note, _ = self._notes.get(note_id, (None, None))
        return note["text"] if note else None
