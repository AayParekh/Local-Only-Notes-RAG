"""vault.py - a searchable index of one source of notes, updated note by note (spec §5.10).

The MCP server's index. Notes are chunked and embedded exactly as the journal pipeline does it (chunk.make_chunker,
embed.embed_documents). A source lists its notes with a stamp each; a refresh re-chunks and re-embeds only the notes
whose stamp changed and drops the ones that are gone. Two sources:
  FolderSource         a folder of .md files (an Obsidian vault); stamp = modified time and size; ids are paths
                       relative to the folder (no "raw/" prefix, §10 item 1)
  dayone.DayOneSource  Day One's own MCP server; stamp = hash of the entry's text; ids are Day One entry ids

Files in the index folder: chunks.parquet (chunk rows, note text included), vectors.npy (one row per chunk) and
manifest.json (settings, source, and the stamp of every note seen). manifest.json is written last, so a stopped
write is caught at the next load and the index is rebuilt.
"""
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading

import numpy as np
import pandas as pd

from journal_rag.core.ingest import find_note_files, read_note_file

INDEX_VERSION = 3   # 3: chunks carry the note's date
# KB:SPEC (§5.10) a change to any of these rebuilds the whole index; the rest of the config only affects search/answers.
INDEX_KEYS = ["embed_model", "chunk_tokens", "overlap_tokens", "header_on"]
CHUNK_COLS = ["chunk_id", "note_id", "title", "kind", "text", "embed_text", "n_tokens", "date"]
# KB:SPEC (§5.10) a folder note's date is the first YYYY-MM-DD in its path or title (daily notes), else "" (undated).
# KB:LIMIT the file's modified time is not used: an edit would move an old note to today.
DATE_IN_NAME = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")


def date_from_name(*names):
    """The first valid YYYY-MM-DD found in the given strings, else ""."""
    for name in names:
        for y, m, d in DATE_IN_NAME.findall(name or ""):
            try:
                return date(int(y), int(m), int(d)).isoformat()
            except ValueError:
                continue
    return ""


class SourceUnavailable(Exception):
    """The source cannot be listed right now (Day One locked or not running). The index is kept as it is."""


def cache_root():
    # KB:PRIVACY (§2) indexes hold note text (chunks.parquet). They stay on this laptop, owner-only (0700), and outside
    # the notes folder, so they are never synced with the notes.
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "journal-rag"


def default_index_dir(notes_dir):
    """~/.cache/journal-rag/<folder name>-<hash of its path>."""
    notes_dir = Path(notes_dir).expanduser().resolve()
    return cache_root() / f"{notes_dir.name}-{hashlib.sha256(str(notes_dir).encode()).hexdigest()[:10]}"


class FolderSource:
    """Every .md file under a folder, skipping dot-folders (.obsidian, .trash) and Attachments."""

    def __init__(self, notes_dir):
        self.notes_dir = Path(notes_dir).expanduser().resolve()
        if not self.notes_dir.is_dir():
            raise FileNotFoundError(f"notes folder not found: {self.notes_dir}")
        self.key = f"folder:{self.notes_dir}"
        self._paths = {}

    def scan(self):
        """{note_id: [mtime_ns, size]}."""
        out, self._paths = {}, {}
        for p in find_note_files(self.notes_dir, skip_hidden=True):
            try:
                st = p.stat()
            except OSError:
                continue
            nid = p.relative_to(self.notes_dir).as_posix()
            out[nid], self._paths[nid] = [st.st_mtime_ns, st.st_size], p
        return out

    def read(self, note_id):
        """(note row with title, kind and text, None) or (None, reason)."""
        note, reason = read_note_file(self._paths[note_id], note_id)
        if note is not None:
            note["date"] = date_from_name(note_id, note["title"])
        return note, reason

    def text(self, note_id):
        """The note's current text, or None. Resolves only inside the folder."""
        p = (self.notes_dir / note_id).resolve()
        if not (p.is_relative_to(self.notes_dir) and p.is_file()):
            return None
        return p.read_text(encoding="utf-8")


class Vault:
    """chunks (RangeIndex, row i = vecs[i]) and vecs for every readable note of one source.

    embed_docs(texts) -> float32 array of unit vectors, one row per text. tok is for tests (chunk.make_chunker).
    """

    def __init__(self, source, index_dir, cfg, embed_docs, tok=None):
        self.source = source
        self.index_dir = Path(index_dir).expanduser()
        self.cfg, self.embed_docs, self._tok = cfg, embed_docs, tok
        self._chunk_note = None   # lazy: loading the tokenizer takes a moment and an unchanged source never needs it
        self.settings = {"version": INDEX_VERSION, **{k: cfg[k] for k in INDEX_KEYS}}
        self.chunks = pd.DataFrame(columns=CHUNK_COLS)
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        self.stamps = {}    # note_id -> stamp of every note seen, readable or not
        self.rejects = {}   # note_id -> reason (unreadable or empty)
        self._lock = threading.Lock()
        self._load()

    # ---- disk -------------------------------------------------------------------------------------------------
    def _load(self):
        manifest = self.index_dir / "manifest.json"
        if not manifest.exists():
            return
        try:
            m = json.loads(manifest.read_text())
            if m.get("settings") != self.settings or m.get("source") != self.source.key:
                return   # other settings or another source: start empty, the next refresh rebuilds
            chunks = pd.read_parquet(self.index_dir / "chunks.parquet")
            vecs = np.load(self.index_dir / "vectors.npy")
        except (OSError, ValueError):
            return
        if len(chunks) != len(vecs) or len(chunks) != m.get("n_chunks"):
            return   # a write was stopped part way
        self.chunks, self.vecs = chunks.reset_index(drop=True), vecs
        self.stamps, self.rejects = m["stamps"], m.get("rejects", {})

    def _save(self):
        self.index_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.index_dir, 0o700)

        def put(name, write):
            tmp = self.index_dir / f".{name}.tmp"
            write(tmp)
            os.replace(tmp, self.index_dir / name)

        def save_vecs(p):
            with open(p, "wb") as f:   # a file object: np.save adds ".npy" to a path that lacks it
                np.save(f, self.vecs)

        put("chunks.parquet", lambda p: self.chunks.to_parquet(p, index=False))
        put("vectors.npy", save_vecs)
        put("manifest.json", lambda p: p.write_text(json.dumps(
            {"settings": self.settings, "source": self.source.key, "n_chunks": len(self.chunks),
             "stamps": self.stamps, "rejects": self.rejects})))

    # ---- refresh ----------------------------------------------------------------------------------------------
    def refresh(self):
        """Bring the index up to date with the source. Returns counts: notes, chunks, unreadable, changed, removed,
        embedded, and `stale` (the reason, or "") when the source could not be listed and the old index was kept."""
        with self._lock:
            counts = {"changed": 0, "removed": 0, "embedded": 0, "stale": ""}
            try:
                stamps = self.source.scan()
            except SourceUnavailable as e:
                # KB:DECISION a source that cannot be listed (Day One locked, MCP access off) keeps the old index rather
                # than emptying it; the tools still answer from it and say it may be out of date.
                counts["stale"] = str(e)
                stamps = None
            if stamps is not None:
                changed = sorted(n for n, s in stamps.items() if self.stamps.get(n) != s)
                removed = set(self.stamps) - set(stamps)
                counts.update(changed=len(changed), removed=len(removed))
                if changed or removed:
                    counts["embedded"] = self._update(stamps, changed, removed)
            n_notes = int(self.chunks["note_id"].nunique()) if len(self.chunks) else 0
            return {"notes": n_notes, "chunks": len(self.chunks), "unreadable": len(self.rejects), **counts}

    def _update(self, stamps, changed, removed):
        if self._chunk_note is None:
            # lazy: chunk imports transformers (seconds), and the server must start fast for its client
            from journal_rag.core.chunk import make_chunker
            self._chunk_note = make_chunker(self.cfg, self._tok)
        drop = set(changed) | removed
        keep = ~self.chunks["note_id"].isin(drop).to_numpy()
        rows = []
        for nid in changed:
            self.rejects.pop(nid, None)
            note, reason = self.source.read(nid)
            if note is None:
                self.rejects[nid] = reason
                continue
            rows.extend({**r, "date": note.get("date", "")}
                        for r in self._chunk_note(nid, note["title"], note["kind"], note["text"]))
        for nid in removed:
            self.rejects.pop(nid, None)
        new = pd.DataFrame(rows, columns=CHUNK_COLS)
        new_vecs = (np.asarray(self.embed_docs(new["embed_text"].tolist()), dtype=np.float32) if len(new)
                    else np.zeros((0, self.vecs.shape[1]), dtype=np.float32))
        old_vecs = self.vecs[keep] if len(self.vecs) else np.zeros((0, new_vecs.shape[1]), dtype=np.float32)
        self.chunks = pd.concat([self.chunks[keep], new], ignore_index=True)
        self.vecs = np.vstack([old_vecs, new_vecs]) if len(old_vecs) or len(new_vecs) else self.vecs[:0]
        # KB:GOTCHA a folder's stamp is taken by scan, before the file is read: an edit made during the read gives a
        # newer stamp, so the next refresh reads the note again.
        self.stamps = dict(stamps)
        # KB:GOTCHA search caches by id(chunks); a new DataFrame can reuse a freed id, so clear them on every change.
        # KB:GOTCHA looked up, not imported: search imports torch (~3 s), and MCP clients drop a server that takes
        # over 5 s to start (oterm via pydantic-ai). Not yet imported means no caches to clear.
        search = sys.modules.get("journal_rag.core.search")
        if search is not None:
            search._bm25_cache.clear()
            search._rare_cache.clear()
        self._save()
        return len(new)

    # ---- reading ----------------------------------------------------------------------------------------------
    def note_text(self, note_id):
        """An indexed note's full text, or None. Only ids in the index are looked up, so nothing else is read."""
        if note_id not in self.stamps or note_id in self.rejects:
            return None
        return self.source.text(note_id)
