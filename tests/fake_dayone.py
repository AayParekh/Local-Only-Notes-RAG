"""Stand-in for `dayone mcp` in tests: serves made-up entries from the JSON file named by FAKE_DAYONE_ENTRIES.

Mirrors what dayone_probe.py found on the real server (2026-12-06): get_entries returns a bare list, newest first,
at most 50 per call, paged by offset; entries have id, body, date, timeZone, userEditDate and a richTextJSON whose
contents list is longer than the page. Writing tools exist but fail, so a test notices if they are ever called.
"""
import json
import os

from mcp.server.mcpserver import MCPServer

server = MCPServer("dayone")


@server.tool()
def get_entries(query: str = "", start_date: str = "", end_date: str = "", limit: int = 10, offset: int = 0) -> str:
    with open(os.environ["FAKE_DAYONE_ENTRIES"]) as f:
        entries = sorted(json.load(f), key=lambda e: e["date"], reverse=True)
    return json.dumps(entries[offset:offset + min(limit, 50)])


@server.tool()
def create_entry(text: str) -> str:
    raise RuntimeError("create_entry must never be called")


@server.tool()
def update_entry(entry_id: str, text: str = "") -> str:
    raise RuntimeError("update_entry must never be called")


if __name__ == "__main__":
    server.run("stdio")
