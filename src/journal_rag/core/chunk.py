"""chunk.py - split notes.parquet into chunks_<tokens>_<overlap>_<header>.parquet (spec §5.2).

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.core.chunk                          # settings from config.yaml
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.core.chunk --set chunk_tokens=250   # one-off, config.yaml untouched

sweep.py calls it with --set for any chunk setting that has no chunks file yet. Prints counts and ids only.
"""
import argparse
import re

import pandas as pd
from transformers import AutoTokenizer

from journal_rag.config import (
    apply_overrides,
    CHUNK_TOKENIZER,
    chunks_path,
    DEFAULT_MAX_TOKENS,
    load_config,
    MODEL_MAX_TOKENS,
)

# KB:GOTCHA also imported by check_embeddings.py; keep one definition.
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Take a piece of text and make sure every part is under the token limit. 
# If it's too long, split on newlines, then on sentence boundaries, then finally just cut it into pieces. 
# Return a list of strings.
def shrink(piece, limit, n_tokens, tok):
    """Cut a piece of text until every part is <= limit tokens."""
    if n_tokens(piece) <= limit:
        return [piece]
    for splitter in (lambda s: s.split("\n"), lambda s: SENT_SPLIT.split(s)):
        parts = [p.strip() for p in splitter(piece) if p.strip()]
        if len(parts) > 1:
            out = []
            for p in parts:
                out.extend(shrink(p, limit, n_tokens, tok))
            return out
    ids = tok(piece, add_special_tokens=False)["input_ids"]
    return [tok.decode(ids[i:i + limit]) for i in range(0, len(ids), limit)]

# Split a note into paragraphs, and pass each paragraph to shrink. Return a list of strings, each of which is <= limit tokens.
def split_to_units(text, limit, n_tokens, tok):
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if para:
            units.extend(shrink(para, limit, n_tokens, tok))
    return units

# Pack a list of units (paragraphs) into chunks, each of which is <= budget tokens.
# If a unit is too long, it will be split into multiple chunks.
# If a unit is too short, it will be combined with other units into a chunk,
# but the overlap parameter ensures that each chunk shares some units with the previous chunk.
# KB:SPEC (§5.2) overlap is whole trailing units (paragraphs/lines/sentences) up to `overlap` tokens, never a mid-unit cut.
# KB:LIMIT (§5.2) very short chunks (~11 tokens) can match too easily; URL/image/table-heavy chunks embed poorly.
# KB:TODO (§5.2) URL/image-link cleanup as an experiment.
def pack(units, budget, overlap, n_tokens):
    items = [(u, n_tokens(u)) for u in units]
    chunks, cur = [], []
    for item in items:
        cur_n = sum(c for _, c in cur)
        if cur and cur_n + item[1] > budget:
            chunks.append([u for u, _ in cur])
            carry, carry_n = [], 0
            for u, c in reversed(cur):
                if carry_n + c > overlap:
                    break
                carry.insert(0, (u, c))
                carry_n += c
            cur = carry
            if sum(c for _, c in cur) + item[1] > budget:
                cur = []
        cur.append(item)
    if cur:
        chunks.append([u for u, _ in cur])
    return chunks


def make_chunker(cfg, tok=None):
    """chunk_note(note_id, title, kind, text) -> chunk rows, with cfg's chunk settings. Shared by main and the MCP
    server, so a vault is chunked exactly as the journal was. `tok` is for tests; by default CHUNK_TOKENIZER."""
    tok = tok or AutoTokenizer.from_pretrained(CHUNK_TOKENIZER)
    # KB:SPEC (§5.2, §9) token counts use CHUNK_TOKENIZER (the BERT vocabulary of bge and MiniLM) for every embedder; the
    # assert below keeps chunks within the embedder's limit, and embed.py re-checks in the embedder's own tokens.
    max_len = min(getattr(tok, "model_max_length", DEFAULT_MAX_TOKENS),
                  MODEL_MAX_TOKENS.get(cfg["embed_model"], DEFAULT_MAX_TOKENS))
    tok.model_max_length = 10**9  # silence the "too long" warning

    def n_tokens(text):
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def chunk_note(note_id, title, kind, text):
        # KB:SPEC (§3) the title goes into embed_text only (capped at 100 chars); `text` stays raw because it is what the LLM sees.
        header = (title[:100] + "\n") if cfg["header_on"] else ""
        budget = cfg["chunk_tokens"] - n_tokens(header)
        units = split_to_units(text, budget, n_tokens, tok)
        rows = []
        for i, parts in enumerate(pack(units, budget, cfg["overlap_tokens"], n_tokens)):
            body = "\n\n".join(parts)
            embed_text = header + body
            n = len(tok(embed_text)["input_ids"])  # KB:GOTCHA counts [CLS]/[SEP] too, so n_tokens can exceed chunk_tokens by 2 (max 402 at 400)
            assert n <= max_len, f"chunk too long ({n} tokens): {note_id}"
            rows.append({"chunk_id": f"{note_id}#{i}", "note_id": note_id, "title": title, "kind": kind,
                         "text": body, "embed_text": embed_text, "n_tokens": n})
        return rows

    chunk_note.max_len = max_len
    return chunk_note


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config.yaml key for this run (repeatable)")
    args = ap.parse_args()
    cfg = load_config()
    apply_overrides(cfg, args.set)
    chunk_note = make_chunker(cfg)
    max_len = chunk_note.max_len

    notes = pd.read_parquet(cfg["processed_dir"] / "notes.parquet")
    # Load the notes DataFrame that was created by ingest.py. Each row is a note, with columns for note_id, title, text, source, kind, and words.

    rows = []
    for r in notes.itertuples():
        rows.extend(chunk_note(r.note_id, r.title, r.kind, r.text))

    df = pd.DataFrame(rows)
    path = chunks_path(cfg)
    df.to_parquet(path, index=False)

    per_note = df.groupby("note_id").size().sort_values(ascending=False)
    t = df["n_tokens"]
    print(f"saved:   {path.name}")
    print(f"chunks:  {len(df)} from {df['note_id'].nunique()} notes")
    print(f"tokens   min/median/max: {t.min()} / {int(t.median())} / {t.max()}  (limit {max_len})")
    # KB:PRIVACY counts and ids only, never note text.
    print(f"chunks per kind:\n{df['kind'].value_counts().to_string()}")
    print(f"most chunks from one note: {per_note.iloc[0]}")
    print(f"share of chunks from the top 10 notes: {per_note.head(10).sum() / len(df):.2f}")


if __name__ == "__main__":
    main()