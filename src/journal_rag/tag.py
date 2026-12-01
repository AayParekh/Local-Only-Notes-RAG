"""tag.py - the tag agent: a local model picks tags for each note from your vocabulary (spec §12, step 3).

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.tag                         # every personal note not tagged yet
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.tag --limit 20              # a first look at 20 notes
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.tag --kinds personal quotes # book-highlight notes too
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.tag --no-hints --out suggestions_nohints.csv
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.tag --redo                  # discard saved suggestions, start over

Needs <data>/tags/vocabulary.yaml, written by you (start from topics.py's vocabulary_draft.yaml):

    tags:
      - name: travel           # must work as an inline hashtag: a letter, then letters, digits, - or _
        description: trips, places visited, packing lists
        topics: [3, 17]        # optional: topics.csv ids; their chunks make this tag a clustering hint

For each note the model (default: llm_model in config.yaml) gets the vocabulary, the note's title and its first
MAX_WORDS words with every #hashtag removed, and, unless --no-hints, the tags whose topics cover a fair share of the
note's chunks. Its reply is held to the vocabulary by a JSON schema (Ollama structured output) and checked again here.

Writes <data>/tags/suggestions.csv (or --out) after every note; re-running continues where it stopped. Columns:
note_id, title, kind, tags (;-separated, most relevant first), existing_tags (the note's own #tags), new_tags (the
picked tags the note does not have yet, as "#a #b", ready to paste), cluster_tags (the hint, also a no-LLM baseline),
truncated, error, model, prompt_sha. Nothing is written into the notes.

Your existing tags double as a check: for each note that has tags in the vocabulary, how many of them the agent (and
the cluster baseline) picked, overall and per tag in <out>_recall.csv (e.g. suggestions_recall.csv). Hints come
from clustering that saw the hashtags, so --no-hints gives the clean number. The terminal gets counts only.
"""
import argparse
import hashlib
import json
import sys

import pandas as pd
import yaml

from journal_rag.config import keep_awake, load_config
from journal_rag.topics import (
    find_hashtags,
    strip_hashtags,
    tag_key,
    TAG_NAME,
    tags_dir,
)

MAX_TAGS = 5
MAX_WORDS = 1500          # KB:LIMIT (§12) longer notes are tagged from their first 1,500 words (suggest_questions' NUM_CTX is 8192)
HINT_SHARE = 0.25         # a tag is a hint when its topics hold at least this share of the note's chunks
ATTEMPTS = 2
SEP = ";"
# KB:DECISION (§12) hashtags are removed from what the model reads, always: it tags from the content, untagged notes are
# treated like tagged ones, and the recall on existing tags is not inflated by copying. Bump if the masking changes.
MASK_VERSION = "hashtags-removed-v1"

SYSTEM = f"""You tag notes from one person's private notes archive. You get a list of tags, each with a description,
and one note. Pick the tags that describe what the note is about, most relevant first: at most {MAX_TAGS}, only from
the list, and none if no tag fits. Tag the note's main subjects, not something it mentions in passing. You may also get
tags suggested by clustering; they are often right but can be wrong, so judge them against the note.
Reply with JSON only."""


def split(cell):
    return [t for t in str(cell).split(SEP) if t]


def load_vocabulary(path):
    if not path.exists():
        sys.exit(f"no {path}: run topics.py, then edit vocabulary_draft.yaml into vocabulary.yaml (same folder).")
    entries = (yaml.safe_load(path.read_text()) or {}).get("tags") or []
    vocab, seen = [], set()
    for e in entries:
        name = str(e.get("name", "")).strip().lstrip("#")
        if not TAG_NAME.fullmatch(name):
            sys.exit(f"{path.name}: tag {name!r} does not work as an inline hashtag (a letter, then letters, digits, "
                     "- or _; no spaces). Rename it, e.g. 'home repair' -> 'home-repair', or drop it.")
        if tag_key(name) in seen:
            sys.exit(f"{path.name}: tag {name!r} appears twice (names are compared ignoring case, - and _)")
        seen.add(tag_key(name))
        vocab.append(dict(name=name, description=" ".join(str(e.get("description") or "").split()),
                          topics={int(t) for t in e.get("topics") or []}))
    if not vocab:
        sys.exit(f"{path.name} has no tags.")
    return vocab


def schema(vocab):
    names = [v["name"] for v in vocab]
    return {"type": "object", "properties": {
        "tags": {"type": "array", "items": {"type": "string", "enum": names}, "maxItems": MAX_TAGS},
    }, "required": ["tags"]}


def cluster_hints(out_dir, vocab):
    """note_id -> hint tags, ordered by the share of the note's chunks their topics hold. {} without topics.py output."""
    path = out_dir / "chunk_topics.parquet"
    by_topic = {t: v["name"] for v in vocab for t in v["topics"]}
    if not path.exists() or not by_topic:
        return {}
    ct = pd.read_parquet(path)
    ct["tag"] = ct["topic"].map(by_topic)
    n = ct.groupby("note_id").size()
    share = ct.dropna(subset=["tag"]).groupby(["note_id", "tag"]).size().div(n, level="note_id")
    hints = {}
    for (note_id, tag), s in share.sort_values(ascending=False).items():
        if s >= HINT_SHARE:
            hints.setdefault(note_id, []).append(tag)
    return hints


def user_message(vocab, note, hint):
    words = strip_hashtags(note["text"]).split()
    lines = ["Tags:"] + [f"- {v['name']}" + (f": {v['description']}" if v["description"] else "") for v in vocab]
    if hint:
        lines += ["", f"Clustering suggests: {', '.join(hint)}"]
    lines += ["", f"Note title: {strip_hashtags(note['title']).strip()}", "Note:", " ".join(words[:MAX_WORDS])]
    return "\n".join(lines), len(words) > MAX_WORDS


def pick_tags(client, model, user, vocab, state):
    """Tags in the model's order, unknown ones and repeats dropped; None after ATTEMPTS unusable replies."""
    from journal_rag.suggest_questions import ask
    canonical = {tag_key(v["name"]): v["name"] for v in vocab}
    for _ in range(ATTEMPTS):
        raw = ask(client, model, SYSTEM, user, state, schema=schema(vocab), temperature=0.0)
        try:
            out = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(out.get("tags"), list):
            continue
        picked = []
        for t in out["tags"]:
            t = canonical.get(tag_key(str(t).strip().lstrip("#")))
            if t and t not in picked:
                picked.append(t)
        return picked[:MAX_TAGS]
    return None


def existing_recall(s, vocab):
    """One row per (note, existing tag that is in the vocabulary): did the agent / the cluster hint pick it?
    Also the number of existing tags that are not in the vocabulary (no way to pick those)."""
    names = {tag_key(v["name"]): v["name"] for v in vocab}
    rows, outside = [], 0
    for r in s.itertuples():
        picked = {tag_key(t) for t in split(r.tags)}
        hinted = {tag_key(t) for t in split(r.cluster_tags)}
        for t in split(r.existing_tags):
            k = tag_key(t)
            if k in names:
                rows.append(dict(tag=names[k], note_id=r.note_id, agent=k in picked, cluster=k in hinted))
            else:
                outside += 1
    return pd.DataFrame(rows, columns=["tag", "note_id", "agent", "cluster"]), outside


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", nargs="+", default=["personal"], help="note kinds to tag (default: personal)")
    ap.add_argument("--model", help="local Ollama model (default: llm_model in config.yaml)")
    ap.add_argument("--limit", type=int, help="tag at most this many notes in this run")
    ap.add_argument("--no-hints", action="store_true", help="do not show the model the clustering hints")
    ap.add_argument("--out", default="suggestions.csv", help="file name in <data>/tags/ (default suggestions.csv)")
    ap.add_argument("--redo", action="store_true", help="discard saved suggestions and start over")
    args = ap.parse_args()

    cfg = load_config()
    model = args.model or cfg["llm_model"]
    out_dir = tags_dir(cfg)
    vocab_path = out_dir / "vocabulary.yaml"
    vocab = load_vocabulary(vocab_path)
    hints = {} if args.no_hints else cluster_hints(out_dir, vocab)
    # KB:DECISION (§12) the sha covers the prompt, the vocabulary file, the masking and the hint setting, so
    # suggestions made against an older vocabulary are never mixed with new ones in one file.
    prompt_sha = hashlib.sha256((SYSTEM + vocab_path.read_text() + MASK_VERSION
                                 + f"|{MAX_WORDS}|{HINT_SHARE}|{not args.no_hints}").encode()).hexdigest()[:12]

    notes = pd.read_parquet(cfg["processed_dir"] / "notes.parquet")
    notes = notes[notes["kind"].isin(args.kinds)].sort_values("note_id").reset_index(drop=True)
    out = out_dir / args.out
    if out.exists() and args.redo:
        out.unlink()
    done = pd.read_csv(out, dtype=str, keep_default_na=False) if out.exists() else pd.DataFrame()
    if len(done) and ((done["prompt_sha"] != prompt_sha).any() or (done["model"] != model).any()):
        sys.exit(f"{out.name} was made with another model, prompt, vocabulary or hint setting; "
                 "pass --redo to start over, or --out another file name to keep it.")
    ok_ids = set(done.loc[done["error"] == "0", "note_id"]) if len(done) else set()   # errored notes are retried
    todo = notes[~notes["note_id"].isin(ok_ids)]
    if args.limit:
        todo = todo.head(args.limit)

    import ollama

    from journal_rag.judge import unload_others
    from journal_rag.suggest_questions import ensure_local
    client = ollama.Client(timeout=300)
    ensure_local(client, model)
    unload_others(client, model)
    keep_awake()
    print(f"tagging {len(todo)} of {len(notes)} notes with {model}, {len(vocab)} tags in the vocabulary"
          + (", no clustering hints" if args.no_hints else f", clustering hints for {len(hints)} notes"))
    state = {"think_arg": True}
    for i, note in enumerate(todo.to_dict("records"), 1):
        hint = hints.get(note["note_id"], [])
        user, truncated = user_message(vocab, note, hint)
        try:
            picked = pick_tags(client, model, user, vocab, state)
        except (Exception, KeyboardInterrupt) as e:   # Ollama down, a timeout, or Ctrl-C: saved rows are kept
            sys.exit(f"\nstopped after {i - 1} notes: {type(e).__name__} {e}\nre-run the same command to continue.")
        existing = find_hashtags(note["text"])
        have = {tag_key(t) for t in existing}
        row = dict(note_id=note["note_id"], title=note["title"], kind=note["kind"], tags=SEP.join(picked or []),
                   existing_tags=SEP.join(existing),
                   new_tags=" ".join(f"#{t}" for t in picked or [] if tag_key(t) not in have),
                   cluster_tags=SEP.join(hint), truncated=int(truncated), error=int(picked is None),
                   model=model, prompt_sha=prompt_sha)
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
        # KB:PRIVACY progress as counts only: note ids next to tags would describe the note's content.
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}")

    s = pd.read_csv(out, dtype=str, keep_default_na=False).drop_duplicates("note_id", keep="last")
    s.to_csv(out, index=False)   # an errored note that was retried keeps only its latest row
    ok = s[s["error"] == "0"]
    picked = ok["tags"].map(split)
    new = ok["new_tags"].map(str.split)
    used = {tag_key(t) for p in picked for t in p}
    print(f"\nsuggestions for {len(ok)} of {len(notes)} notes ({(s['error'] != '0').sum()} without a usable reply)")
    print(f"tags per note: mean {picked.str.len().mean():.1f}; notes with none: {(picked.str.len() == 0).sum()}")
    print(f"new tags to add: {new.str.len().sum()} on {(new.str.len() > 0).sum()} notes (column new_tags)")
    print(f"vocabulary tags never picked: {len(vocab) - len(used)} of {len(vocab)}")

    rec, outside = existing_recall(ok, vocab)
    if len(rec):
        per_tag = rec.groupby("tag").agg(n_notes=("note_id", "size"), agent_recall=("agent", "mean"),
                                         cluster_recall=("cluster", "mean")).round(3)
        recall_file = out.with_name(f"{out.stem}_recall.csv")
        per_tag.sort_values("n_notes", ascending=False).to_csv(recall_file)
        print(f"\nexisting tags recovered (over {rec['note_id'].nunique()} notes that have tags in the vocabulary):")
        print(f"  agent:   {int(rec['agent'].sum())} of {len(rec)} ({rec['agent'].mean():.0%})")
        if not args.no_hints:
            print(f"  cluster: {int(rec['cluster'].sum())} of {len(rec)} ({rec['cluster'].mean():.0%})")
            print("  hints on: clustering saw the hashtags, so these flatter the agent; --no-hints for the clean number")
        print(f"  existing tags not in the vocabulary (cannot be recovered): {outside}")
        print(f"  per tag: {recall_file.name}")
    print(f"suggestions in {out} (private data folder)")


if __name__ == "__main__":
    main()
