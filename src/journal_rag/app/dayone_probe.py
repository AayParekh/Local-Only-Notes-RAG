"""dayone_probe.py - what Day One's MCP server returns, without printing any journal text (spec §5.10).

    uv run python -m journal_rag.app.dayone_probe              # schemas, one page, paging and date-window checks
    uv run python -m journal_rag.app.dayone_probe --full       # also page through every entry and time it
    uv run python -m journal_rag.app.dayone_probe --dayone /usr/local/bin/dayone

Starts `dayone mcp` (Day One's own local server, Settings > Labs) over stdio, the way an MCP client would, and calls
only list_journals and get_entries: never create_entry or update_entry. It answers what a Day One sync needs:
  1. can every entry be listed: offset paging with no search query, or date windows?
  2. which field is a stable entry id?
  3. is there a modified date (so a sync can ask for changed entries only)?
  4. how long one call takes (so: how often a full re-fetch is affordable)?

KB:PRIVACY (§2) prints Day One's tool schemas, field names, types, string lengths, counts, timings and date formats
with every digit masked as 9. Never an entry's text, title, tags or a journal name; entries are held in memory only.
"""
import argparse
import asyncio
from collections import defaultdict
from datetime import date, datetime, timedelta
import json
import re
import shutil
import statistics
import time

from mcp import Client, StdioServerParameters

APP_CLI = "/Applications/Day One.app/Contents/MacOS/dayone"
ID_KEYS = ("id", "uuid", "entry_id", "entryId", "entryUUID", "entry_uuid", "identifier")
DATEISH = re.compile(r"date|time|modified|updated|created|edited", re.I)
MODIFIED = re.compile(r"modif|updat|edit", re.I)
DATE_VALUE = re.compile(r"[\dT:\-+.Z /]{6,40}")   # only strings made of these are shown, digits masked
PAGE = 50   # get_entries' documented maximum


def mask(value):
    return re.sub(r"\d", "9", value)


def decode(x):
    """JSON held inside strings, decoded all the way down."""
    # KB:GOTCHA a tool that returns a JSON *string* arrives as {"result": "<json>"} in structured_content (mcp 2.x).
    if isinstance(x, str) and x.lstrip()[:1] in ("{", "["):
        try:
            return decode(json.loads(x))
        except ValueError:
            return x
    if isinstance(x, dict):
        return {k: decode(v) for k, v in x.items()}
    if isinstance(x, list):
        return [decode(v) for v in x]
    return x


def result_text(result):
    return "".join(getattr(c, "text", "") for c in result.content)


def parse(result):
    """The tool result as Python data: structured content, else its text parsed as JSON, else None."""
    if result.structured_content is not None:
        data = decode(result.structured_content)
        if isinstance(data, dict) and list(data) == ["result"] and isinstance(data["result"], str):
            return None   # a plain-text reply in the {"result": ...} wrapper
        return data
    decoded = decode(result_text(result))
    return decoded if isinstance(decoded, (dict, list)) else None


# Field labels a plain-text reply might use ("Date: ...", "UUID: ..."). Only these words are ever reported.
LABELS = ["id", "uuid", "entry id", "date", "created", "creation date", "modified", "modified date", "updated",
          "edited", "journal", "tags", "starred", "text", "title", "location", "weather", "time zone"]


def describe_text(text):
    """A non-JSON reply, described without its content: sizes, and which known labels start a line."""
    lines = text.splitlines()
    found = sorted({lab for lab in LABELS for line in lines
                    if re.match(rf"\s*[*#\-]*\s*{re.escape(lab)}\s*\**\s*:", line, re.I)})
    seps = sum(1 for line in lines if re.fullmatch(r"\s*(-{3,}|={3,}|\*{3,})\s*", line))
    print(f"    plain text: {len(text)} chars, {len(lines)} lines, {seps} separator lines (---)")
    print(f"    labels at line starts: {found or 'none of the known ones'}")


def collect(obj, path, stats):
    """Per field path: types seen, string lengths, list lengths and masked date formats. No values kept."""
    s = stats[path]
    if isinstance(obj, dict):
        s["types"].add("object")
        for k, v in obj.items():
            collect(v, f"{path}.{k}" if path else k, stats)
    elif isinstance(obj, list):
        s["types"].add("list")
        s["list_lens"].append(len(obj))
        for x in obj:
            collect(x, f"{path}[]", stats)
    else:
        s["types"].add(type(obj).__name__)
        if isinstance(obj, str):
            s["lens"].append(len(obj))
            if DATEISH.search(path.rsplit(".", 1)[-1]) and DATE_VALUE.fullmatch(obj):
                s["fmts"].add(mask(obj))


def print_shape(data):
    stats = defaultdict(lambda: {"types": set(), "lens": [], "list_lens": [], "fmts": set()})
    collect(data, "", stats)
    for path in sorted(stats):
        s = stats[path]
        line = f"    {path or '(top)'}: {'/'.join(sorted(s['types']))}"
        if s["list_lens"]:
            line += f", list of {max(s['list_lens'])}"
        if s["lens"]:
            line += f", {len(s['lens'])} strings, length median {int(statistics.median(s['lens']))} max {max(s['lens'])}"
        if s["fmts"]:
            line += f", formats {sorted(s['fmts'])[:3]}"
        print(line)


def find_entries(data):
    """The shallowest list of objects in the result: the entries."""
    # KB:GOTCHA not the largest list: each Day One entry holds richTextJSON.contents, a longer list of text runs.
    level = [data]
    while level:
        for x in level:
            if isinstance(x, list) and x and all(isinstance(e, dict) for e in x):
                return x
        level = [v for x in level for v in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else [])]
    return []


def id_key(entries):
    keys = set().union(*(e.keys() for e in entries)) if entries else set()
    return next((k for k in ID_KEYS if k in keys), None)


def date_keys(entries):
    keys = set().union(*(e.keys() for e in entries)) if entries else set()
    return sorted(k for k in keys if DATEISH.search(k) and any(isinstance(e.get(k), str) for e in entries))


def as_date(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


class Probe:
    def __init__(self, client, props):
        self.c, self.props, self.times, self.described = client, props, [], False

    def supports(self, *names):
        return all(n in self.props for n in names)

    async def get(self, label, **args):
        args = {k: v for k, v in args.items() if k in self.props}
        t0 = time.perf_counter()
        r = await self.c.call_tool("get_entries", args, read_timeout_seconds=120)
        dt = time.perf_counter() - t0
        self.times.append(dt)
        if r.is_error:
            # an error message is Day One's own text, about the arguments; cut short all the same
            print(f"  {label}: ERROR {''.join(getattr(c, 'text', '') for c in r.content)[:200]!r}")
            return None, []
        data = parse(r)
        entries = find_entries(data) if data is not None else []
        print(f"  {label}: {len(entries)} entries in {dt:.2f} s" + ("" if data is not None else " (reply is not JSON)"))
        if data is None and not self.described:
            describe_text(result_text(r))
            self.described = True
        return data, entries


def ids(entries, key):
    return [str(e.get(key)) for e in entries] if key else []


async def run(args):
    params = StdioServerParameters(command=args.dayone, args=["mcp"])
    t0 = time.perf_counter()
    async with Client(params) as c:
        print(f"connected in {time.perf_counter() - t0:.1f} s\n\nTOOLS (Day One's own schemas)")
        tools = {t.name: t for t in (await c.list_tools()).tools}
        for t in tools.values():
            schema = t.input_schema or {}
            req = set(schema.get("required", []))
            params_ = [f"{k}{'*' if k in req else ''}:{v.get('type', '?')}" for k, v in schema.get("properties", {}).items()]
            print(f"  {t.name}({', '.join(params_)})" + ("  [has output schema]" if t.output_schema else ""))
        if "get_entries" not in tools:
            print("\nno get_entries tool: stopping")
            return
        props = (tools["get_entries"].input_schema or {}).get("properties", {})
        p = Probe(c, props)

        if "list_journals" in tools:
            r = await c.call_tool("list_journals", {})
            data = parse(r)
            print(f"\nlist_journals: {len(find_entries(data)) if data is not None else '?'} journals with MCP access")

        print("\nGET_ENTRIES")
        data, first = await p.get(f"no filters, limit {PAGE}", limit=PAGE)
        if data is None:
            print("\n  the reply is plain text, not JSON: a sync would have to parse that format. Stopping here.")
            return
        print("\n  reply shape (field: type, lengths; no values):")
        print_shape(data)
        key, dkeys = id_key(first), date_keys(first)
        print(f"\n  id field: {key or 'NONE FOUND (fields: ' + ', '.join(sorted(first[0].keys())) + ')' if first else '-'}")
        print(f"  date fields: {dkeys or 'none'}; looks like a modified date: {[k for k in dkeys if MODIFIED.search(k)] or 'NO'}")
        if key:
            print(f"  ids unique within the page: {len(set(ids(first, key))) == len(first)}")
        created = next((k for k in dkeys if re.search(r"creat", k, re.I)), dkeys[0] if dkeys else None)
        if created:
            ds = [d for d in (as_date(e.get(created)) for e in first) if d]
            order = ("newest first" if ds == sorted(ds, reverse=True) else
                     "oldest first" if ds == sorted(ds) else "unordered")
            print(f"  order by {created}: {order}")

        paging = None
        print("\n  offset paging with no query:")
        if p.supports("offset") and key:
            _, a = await p.get("    limit 5, offset 0", limit=5, offset=0)
            _, b = await p.get("    limit 5, offset 5", limit=5, offset=5)
            overlap = len(set(ids(a, key)) & set(ids(b, key)))
            paging = "offset" if a and b and not overlap else None
            print(f"    pages overlap: {overlap} of {len(b)} -> offset paging {'WORKS' if paging else 'does not work'}")
        else:
            print("    not testable (no offset parameter or no id field)")

        print("\n  date windows (start_date / end_date):")
        if p.supports("start_date", "end_date"):
            today = date.today()
            for label, start in (("last 30 days", today - timedelta(days=30)), ("since 2000", date(2000, 1, 1))):
                _, es = await p.get(f"    {label}", start_date=start.isoformat(), end_date=today.isoformat(), limit=PAGE)
                if created and es:
                    ds = [as_date(e.get(created)) for e in es]
                    inside = all(d and start <= d.date() <= today for d in ds)
                    print(f"      all within the window by {created}: {inside}")
                if label == "since 2000" and len(es) == PAGE and p.supports("offset") and key:
                    _, more = await p.get("    since 2000, offset 50", start_date=start.isoformat(),
                                          end_date=today.isoformat(), limit=PAGE, offset=PAGE)
                    overlap = len(set(ids(es, key)) & set(ids(more, key)))
                    print(f"      offset inside a date window: overlap {overlap} -> "
                          f"{'WORKS' if more and not overlap else 'does not work'}")
            paging = paging or "date windows"
        else:
            print("    not supported")

        if args.full and key:
            print(f"\nFULL FETCH by {paging or 'nothing (no way to page found)'}")
            seen, t1 = set(), time.perf_counter()
            if paging == "offset":
                off = 0
                while True:
                    _, es = await p.get(f"  offset {off}", limit=PAGE, offset=off)
                    new = set(ids(es, key)) - seen
                    seen |= new
                    if len(es) < PAGE or not new:
                        break
                    off += PAGE
            elif paging == "date windows":
                # month by month; a month with 50 entries may be cut off (reported)
                start, full = date(2010, 1, 1), 0   # Day One launched in 2011
                while start <= date.today():
                    end = (start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
                    args_ = dict(start_date=start.isoformat(), end_date=end.isoformat(), limit=PAGE)
                    args_ = {k: v for k, v in args_.items() if k in props}
                    r = await c.call_tool("get_entries", args_, read_timeout_seconds=120)
                    es = find_entries(parse(r)) if not r.is_error else []
                    seen |= set(ids(es, key))
                    full += len(es) == PAGE
                    start = end + timedelta(days=1)
                print(f"  months at the {PAGE}-entry cap (possibly cut off): {full}")
            print(f"  {len(seen)} distinct entries in {time.perf_counter() - t1:.1f} s")

        if p.times:
            print(f"\nget_entries call time: median {statistics.median(p.times):.2f} s, max {max(p.times):.2f} s "
                  f"over {len(p.times)} calls")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dayone", default=APP_CLI, help=f"Day One's CLI (default {APP_CLI})")
    ap.add_argument("--full", action="store_true", help="also page through every entry and time it (counts only)")
    args = ap.parse_args()
    if not shutil.which(args.dayone):
        raise SystemExit(f"Day One's CLI not found at {args.dayone!r}. Check Day One > Settings > Labs, or pass --dayone.")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
