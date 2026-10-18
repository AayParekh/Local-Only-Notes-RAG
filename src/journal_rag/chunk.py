import re

import pandas as pd
from transformers import AutoTokenizer

from journal_rag.config import chunks_path, load_config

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
# KB:TODO (§5.2) `--set key=value` to change chunk size per run; URL/image-link cleanup as an experiment.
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


def main():
    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg["embed_model"])
    # KB:SPEC (§5.2, §9) token counts use the embedder's own tokenizer; the assert below guards against silent truncation.
    max_len = min(tok.model_max_length, 512)
    tok.model_max_length = 10**9  # silence the "too long" warning

    def n_tokens(text):
        return len(tok(text, add_special_tokens=False)["input_ids"])

    notes = pd.read_parquet(cfg["processed_dir"] / "notes.parquet") 
    # Load the notes DataFrame that was created by ingest.py. Each row is a note, with columns for note_id, title, text, source, kind, and words.
    
    rows = []
    for r in notes.itertuples():
        # KB:SPEC (§3) the title goes into embed_text only (capped at 100 chars); `text` stays raw because it is what the LLM sees.
        header = (r.title[:100] + "\n") if cfg["header_on"] else ""
        budget = cfg["chunk_tokens"] - n_tokens(header)
        units = split_to_units(r.text, budget, n_tokens, tok)
        for i, parts in enumerate(pack(units, budget, cfg["overlap_tokens"], n_tokens)):
            text = "\n\n".join(parts)
            embed_text = header + text
            n = len(tok(embed_text)["input_ids"])  # KB:GOTCHA counts [CLS]/[SEP] too, so n_tokens can exceed chunk_tokens by 2 (max 402 at 400)
            assert n <= max_len, f"chunk too long ({n} tokens): {r.note_id}"
            rows.append({
                "chunk_id": f"{r.note_id}#{i}",
                "note_id": r.note_id,
                "title": r.title,
                "kind": r.kind,
                "text": text,
                "embed_text": embed_text,
                "n_tokens": n,
            })
    # Builds each note's header from its title, subtracts the header's token count from the budget, then splits, packs, and 
    # assembles the rows into chunks. 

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