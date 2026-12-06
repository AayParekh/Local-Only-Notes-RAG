"""mcp_server.py - search and ask your own notes from a local MCP client (spec §5.10).

    uv run python -m journal_rag.mcp_server --notes-dir ~/Notes --build   # first index (downloads bge-small once)
    uv run python -m journal_rag.mcp_server --dayone --build              # the same for Day One's entries
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.mcp_server --dayone     # serve over stdio (the client runs this)

Sources: --notes-dir, a folder of .md files (an Obsidian vault); or --dayone, Day One's entries read through Day One's
own MCP server (Settings > Labs; Mac only, see dayone.py). An MCP client starts the serve command itself; point its
server config at it (README). Tools:
    search_notes(query, k)   ranked passages with note id, title and score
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
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)


# KB:GOTCHA mcp>=2 sends structured output (and an output schema) only for typed returns such as TypedDict; a bare
# `-> dict` is sent as JSON text with no structured_content.
class Passage(TypedDict):
    rank: int
    note_id: str
    title: str
    score: float
    text: str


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


INSTRUCTIONS = """\
Tools over the user's own notes or journal entries, stored on this computer.
- search_notes: start here for any question about the notes. It returns ranked passages; answer from them and name
  the notes (title) you used. Journal entry titles start with the entry's date. Passages are short; if one is cut
  off, or the question asks for a whole list or everything about one topic, call read_note on its note_id.
- read_note: the full text of one note or entry, by the note_id that search_notes returned.
- ask_notes: a short answer written by a separate local model, with [n] citations and a citation check. Slower
  (about 5-20 s). Use it when the user asks you to "ask my notes", or for a quick cited answer.
Answer only from what the tools return. If nothing relevant comes back, say the notes do not seem to cover it.
Never claim a note says something it does not; quote it when exactness matters. If a result has a warning, tell the
user the notes may be out of date."""


def log(msg):
    # KB:PRIVACY (§2, §5.10) stderr gets counts and timings only: never a query, a title or note text.
    print(f"[journal-rag] {msg}", file=sys.stderr, flush=True)


class Notes:
    """The vault plus the embedder, loaded on first use. model / embed_docs / tok are for tests (no model loads)."""

    def __init__(self, source, index_dir, cfg, model=None, embed_docs=None, tok=None):
        self.cfg, self._model, self._embed_override = cfg, model, embed_docs
        self.lock = threading.Lock()   # tools run in worker threads; one call at a time (one answer model anyway)
        self.vault = Vault(source, index_dir, cfg, self._embed_docs, tok)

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
            log(f"index updated in {time.perf_counter() - t0:.1f} s: {stats['changed']} notes changed, "
                f"{stats['removed']} removed, {stats['embedded']} chunks embedded; "
                f"{stats['notes']} notes, {stats['chunks']} chunks")
        if stats["stale"]:
            log(f"source not read, answering from the saved index: {stats['stale']}")
        if not stats["chunks"]:
            raise ToolError("no notes indexed" + (f": {stats['stale']}" if stats["stale"] else
                                                  ": the source has no readable notes"))
        return stats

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
                        "score": round(s, 3), "text": clean_links(v.chunks.at[i, "text"])}
                       for r, (i, s) in enumerate(hits, 1)]
            log(f"search_notes: {len(results)} passages in {time.perf_counter() - t0:.1f} s")
            return {"results": results, "notes_indexed": stats["notes"], "warning": warning(stats)}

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
