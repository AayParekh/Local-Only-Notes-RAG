from pathlib import Path
import re

import pandas as pd

from journal_rag.config import load_config

# KB:SPEC (§1) attachments are out of scope for now; images stay out, PDFs/Word maybe later (open item 4).
SKIP_DIRS = {"Attachments"}
HIGHLIGHT_TAG = re.compile(r"#readinghighlights\b", re.IGNORECASE)

# KB:LIMIT (§3) `kind` is per note: commentary written inside a #readingHighlights note counts as "quotes",
# so it is hidden when searching kinds=["personal"]. A per-chunk marker would fix it (open item 3).
def get_kind(text: str) -> str:
    return "quotes" if HIGHLIGHT_TAG.search(text) else "personal"

# Find every file ending in '.md' in the raw_dir, recursively, except for any that are in a directory in SKIP_DIRS.
# Return a list of Path objects, sorted by relative path.
# KB:DECISION (§5.10) skip_hidden (the MCP server's vaults) also skips dot-folders and dot-files such as .obsidian and
# .trash; the journal's ingest keeps it off, so its note set and ids stay what the eval was scored on.
def find_note_files(raw_dir: Path, skip_hidden=False):
    files = []
    for p in sorted(raw_dir.rglob("*.md")):
        rel = p.relative_to(raw_dir) # strips the long prefix, so /Users/.../raw/Attachments/x.md becomes Attachments/x.md.
        if any(part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if skip_hidden and any(part.startswith(".") for part in rel.parts):
            continue
        files.append(p)
    return files


def read_note_file(p: Path, note_id: str):
    """(note row, None) for a readable non-empty note, else (None, reason). The row has no `words` column."""
    try:
        text = p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as e:
        return None, type(e).__name__
    if not text.strip():
        return None, "empty"
    return {"note_id": note_id, "title": get_title(text, p.stem), "text": text, "source": str(p),
            "kind": get_kind(text)}, None

# Look at the first non-empty line of text. If it starts with "# ", return the rest of that line as the title. 
# Otherwise, return the fallback (usually the filename stem).
# KB:GOTCHA the spec says "first `# ` heading" but this only accepts a heading on the first non-empty line.
# Loosening it changes titles -> embed_text -> the embedding cache hash, so it forces a re-chunk and re-embed.
def get_title(text: str, fallback: str) -> str:
    # Title = first non-empty line if it is a "# heading", else the filename.
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("# "):
            return s[2:].strip() or fallback
        break
    return fallback


def main():
    cfg = load_config()
    raw_dir, out_dir = cfg["raw_dir"], cfg["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # Loads the config, pulls out the two folders it needs, and creates the output folder if it's missing

    # Each note becomes a dictionary. 
    rows, rejects = [], []
    for p in find_note_files(raw_dir):
        # KB:GOTCHA relative to data_root, not raw_dir, so ids start with "raw/"; see config.py. The MCP server's
        # ids are relative to the vault instead (§10 item 1, settled 2026-12-06: the journal keeps its prefix).
        note_id = p.relative_to(cfg["data_root"]).as_posix()
        row, reason = read_note_file(p, note_id)
        if row is None:
            rejects.append({"note_id": note_id, "reason": reason})
        else:
            rows.append(row)

    df = pd.DataFrame(rows) # Turn the list of dictionaries into a DataFrame. Each dictionary becomes a row, and the keys become column names.
    assert df["note_id"].is_unique, "duplicate note_id" # Ensure all note IDs are unique
    df["words"] = df["text"].str.split().str.len() # Count the number of words in each note by splitting the text on whitespace and counting the resulting list's length.

    df.to_parquet(out_dir / "notes.parquet", index=False) # Parquet is a fast, compressed, columnar format. CSV works, too, but it can mess up notes that contain commas and quotes
    pd.DataFrame(rejects, columns=["note_id", "reason"]).to_csv(
        out_dir / "rejects.csv", index=False
    )

    # Stats only: numbers, never note text or titles.
    # KB:PRIVACY (§2) keep it that way; near-duplicate detection is not done (§5.1), only exact duplicates.
    w = df["words"]
    print(f"notes kept:        {len(df)}")
    print(f"notes rejected:    {len(rejects)}  (see rejects.csv)")
    print(f"words  min/median/p90/max: "
          f"{w.min()} / {int(w.median())} / {int(w.quantile(0.9))} / {w.max()}")
    print(f"notes <= 20 words: {(w <= 20).sum()}")
    print(f"notes > 2000 words: {(w > 2000).sum()}")
    print(f"exact-duplicate texts: {df['text'].duplicated().sum()}")
    print(df.sort_values("words").tail(10)[["words"]])
    print(df["kind"].value_counts().to_string())


if __name__ == "__main__":
    main()