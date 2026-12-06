"""vault.py - a searchable index of one folder of .md notes, kept current by modified time (spec §5.10).

The MCP server's index. Notes are read, chunked and embedded exactly as the journal pipeline does it (ingest.read_note_file,
chunk.make_chunker, embed.embed_documents), with two differences: note ids are paths relative to the vault (no "raw/"
prefix, §10 item 1), and a refresh re-chunks and re-embeds only the notes whose modified time or size changed.

Files in the index folder: chunks.parquet (chunk rows, note text included), vectors.npy (one row per chunk) and
manifest.json (settings, and the stamp of every file seen). manifest.json is written last, so a stopped write is
caught at the next load and the index is rebuilt.
"""
import hashlib
import json
import os
from pathlib import Path
import threading

import numpy as np
import pandas as pd

from journal_rag import search
from journal_rag.chunk import make_chunker
from journal_rag.ingest import find_note_files, read_note_file

INDEX_VERSION = 1
# KB:SPEC (§5.10) a change to any of these rebuilds the whole index; the rest of the config only affects search/answers.
INDEX_KEYS = ["embed_model", "chunk_tokens", "overlap_tokens", "header_on"]
CHUNK_COLS = ["chunk_id", "note_id", "title", "kind", "text", "embed_text", "n_tokens"]


def default_index_dir(notes_dir):
    """~/.cache/journal-rag/<vault name>-<hash of its path>: outside the vault, so it is never synced with the notes."""
    # KB:PRIVACY (§2) the index holds note text (chunks.parquet). It stays on this laptop and is created owner-only (0700).
    notes_dir = Path(notes_dir).expanduser().resolve()
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "journal-rag"
    return base / f"{notes_dir.name}-{hashlib.sha256(str(notes_dir).encode()).hexdigest()[:10]}"


class Vault:
    """chunks (RangeIndex, row i = vecs[i]) and vecs for every readable note under notes_dir.

    embed_docs(texts) -> float32 array of unit vectors, one row per text. tok is for tests (chunk.make_chunker).
    Not thread-safe by itself: the server calls it under one lock.
    """

    def __init__(self, notes_dir, index_dir, cfg, embed_docs, tok=None):
        self.notes_dir = Path(notes_dir).expanduser().resolve()
        if not self.notes_dir.is_dir():
            raise FileNotFoundError(f"notes folder not found: {self.notes_dir}")
        self.index_dir = Path(index_dir).expanduser()
        self.cfg, self.embed_docs, self._tok = cfg, embed_docs, tok
        self._chunk_note = None   # lazy: loading the tokenizer takes a moment and an unchanged vault never needs it
        self.settings = {"version": INDEX_VERSION, **{k: cfg[k] for k in INDEX_KEYS}}
        self.chunks = pd.DataFrame(columns=CHUNK_COLS)
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        self.stamps = {}    # note_id -> [mtime_ns, size] of every .md file seen, readable or not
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
            if m.get("settings") != self.settings or m.get("notes_dir") != str(self.notes_dir):
                return   # other settings or another vault: start empty, the next refresh rebuilds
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

        put("chunks.parquet", lambda p: self.chunks.to_parquet(p, index=False))
        def save_vecs(p):
            with open(p, "wb") as f:   # a file object: np.save adds ".npy" to a path that lacks it
                np.save(f, self.vecs)

        put("vectors.npy", save_vecs)
        put("manifest.json", lambda p: p.write_text(json.dumps(
            {"settings": self.settings, "notes_dir": str(self.notes_dir), "n_chunks": len(self.chunks),
             "stamps": self.stamps, "rejects": self.rejects})))

    # ---- refresh ----------------------------------------------------------------------------------------------
    def scan(self):
        """{note_id: (path, [mtime_ns, size])} for every .md file the index should hold."""
        out = {}
        for p in find_note_files(self.notes_dir, skip_hidden=True):
            try:
                st = p.stat()
            except OSError:
                continue
            out[p.relative_to(self.notes_dir).as_posix()] = (p, [st.st_mtime_ns, st.st_size])
        return out

    def refresh(self):
        """Bring the index up to date with the folder. Returns counts: notes, chunks, changed, removed, embedded."""
        with self._lock:
            files = self.scan()
            changed = sorted(n for n, (_, stamp) in files.items() if self.stamps.get(n) != stamp)
            removed = set(self.stamps) - set(files)
            counts = {"changed": len(changed), "removed": len(removed), "embedded": 0}
            if changed or removed:
                counts["embedded"] = self._update(files, changed, removed)
            n_notes = int(self.chunks["note_id"].nunique()) if len(self.chunks) else 0
            return {"notes": n_notes, "chunks": len(self.chunks), "unreadable": len(self.rejects), **counts}

    def _update(self, files, changed, removed):
        if self._chunk_note is None:
            self._chunk_note = make_chunker(self.cfg, self._tok)
        drop = set(changed) | removed
        keep = ~self.chunks["note_id"].isin(drop).to_numpy()
        rows = []
        for nid in changed:
            self.rejects.pop(nid, None)
            note, reason = read_note_file(files[nid][0], nid)
            if note is None:
                self.rejects[nid] = reason
                continue
            rows.extend(self._chunk_note(nid, note["title"], note["kind"], note["text"]))
        for nid in removed:
            self.rejects.pop(nid, None)
        new = pd.DataFrame(rows, columns=CHUNK_COLS)
        new_vecs = (np.asarray(self.embed_docs(new["embed_text"].tolist()), dtype=np.float32) if len(new)
                    else np.zeros((0, self.vecs.shape[1]), dtype=np.float32))
        old_vecs = self.vecs[keep] if len(self.vecs) else np.zeros((0, new_vecs.shape[1]), dtype=np.float32)
        self.chunks = pd.concat([self.chunks[keep], new], ignore_index=True)
        self.vecs = np.vstack([old_vecs, new_vecs]) if len(old_vecs) or len(new_vecs) else self.vecs[:0]
        # KB:GOTCHA the stamp is the one taken by scan, before the file was read: an edit made during the read gives
        # a newer stamp, so the next refresh reads the note again.
        self.stamps = {n: stamp for n, (_, stamp) in files.items()}
        # KB:GOTCHA search caches by id(chunks); a new DataFrame can reuse a freed id, so clear them on every change.
        search._bm25_cache.clear()
        search._rare_cache.clear()
        self._save()
        return len(new)

    # ---- reading ----------------------------------------------------------------------------------------------
    def note_path(self, note_id):
        """The file of an indexed note, or None. Only ids in the index resolve, so no path outside the vault is read."""
        if note_id not in self.stamps or note_id in self.rejects:
            return None
        p = (self.notes_dir / note_id).resolve()
        return p if p.is_relative_to(self.notes_dir) and p.is_file() else None
