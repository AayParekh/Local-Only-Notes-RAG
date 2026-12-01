"""topics.py - find the topics in your notes with BERTopic and name them with a local model (spec §12, step 1).

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.topics                        # personal notes, config's embedder
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.topics --min-cluster-size 10  # more, smaller topics
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.topics --no-labels            # clusters and keywords only, no LLM

Clusters the chunks of the current chunks file (config.yaml's chunk settings) using their cached embeddings
(embed.load_or_build, so nothing is re-embedded on a cache hit): UMAP -> HDBSCAN -> c-TF-IDF keywords per topic.
A local model (default: judge_model in config.yaml) then names each topic from its keywords and the 3 chunks
nearest its centre, as a hashtag-ready name ("travel", "home-repair").

Your existing inline #tags are counted too. The draft vocabulary starts from them (every tag on MIN_NOTES+ notes,
with `existing_notes`), adds the named topics, merges a topic into an existing tag of the same name, and gives every
other topic a `similar_existing` line: the existing tag most common among its notes.

Writes to <data>/tags/ (private): topics.csv (one row per topic), chunk_topics.parquet (chunk_id, note_id, topic;
tag.py reads it for hints), hashtags.csv (existing tags, notes per tag), topics_meta.json (settings) and
vocabulary_draft.yaml (a starting point: edit it into vocabulary.yaml, which this script never touches).
The terminal gets counts only: labels, keywords and hashtags are note-derived, so they stay in the files.
"""
import argparse
from collections import Counter, defaultdict
import json
import re
import sys

import numpy as np
import pandas as pd
import yaml

from journal_rag.config import chunks_path, keep_awake, load_config

SEED = 42
MIN_CLUSTER_SIZE = 15
MIN_SAMPLES = 5
MIN_NOTES = 3             # a topic drawn from fewer notes, or an existing tag on fewer notes, stays out of the draft
SIMILAR_SHARE = 0.25      # similar_existing is shown when that tag is on at least this share of the topic's notes
N_EXAMPLES = 3            # chunks nearest the topic centre that the labelling model reads
N_KEYWORDS = 10
EXAMPLE_WORDS = 120
ATTEMPTS = 2
# KB:DECISION (§12) URL and markdown debris would top the keyword lists of every topic (spec §5.2 URL-heavy chunks).
EXTRA_STOP_WORDS = {"http", "https", "www", "com", "org", "html", "png", "jpg", "jpeg", "md", "pdf", "amp"}

LABEL_SYSTEM = """You name topics found by clustering passages from one person's private notes. You get a topic's
keywords and a few passages from it. Reply with a tag for the topic that works as a hashtag: one lowercase word, or
two or three joined with hyphens (for example "travel", "home-repair", "career"). It should be the kind of tag a
person would file several notes under, not a summary of one passage. Prefer a plain everyday word over a specific
name. Also give a description: one sentence of at most 15 words saying which notes the tag covers, with no names,
quotes or details taken from the passages. Reply with JSON only."""
LABEL_SCHEMA = {"type": "object", "properties": {
    "label": {"type": "string"},
    "description": {"type": "string"},
}, "required": ["label", "description"]}

# KB:SPEC (§12) inline hashtags, not nested: '#' at a word start, a letter, then letters, digits, '_' or '-'. The
# lookbehind skips URL anchors (page#section), '##' headings and HTML entities; a '# heading' has a space, so never matches.
HASHTAG = re.compile(r"(?<![\w#/&])#([A-Za-z][\w-]*)")
# A tag name tag.py accepts: what HASHTAG would read back after you paste "#name" into a note.
TAG_NAME = re.compile(r"[A-Za-z][\w-]*")
# KB:DECISION (§12) #readingHighlights is ingest's `kind` marker (ingest.HIGHLIGHT_TAG), not a topic, so it is no tag here.
IGNORED_HASHTAGS = {"readinghighlights"}


# KB:DECISION (§12) one tag ignoring case, "-" and "_": #personalFinance, #personal-finance and #personal_finance.
def tag_key(name):
    return name.lower().replace("-", "").replace("_", "")


def find_hashtags(text):
    """A note's tags as written, without '#', in order of first use; one per tag_key; the kind marker left out."""
    out, seen = [], set()
    for h in HASHTAG.findall(text):
        h = h.rstrip("-_")
        if tag_key(h) not in seen and tag_key(h) not in IGNORED_HASHTAGS:
            seen.add(tag_key(h))
            out.append(h)
    return out


def strip_hashtags(text):
    """The text without its hashtags (the kind marker too), so a model has to tag from the content."""
    return HASHTAG.sub("", text)


def tags_dir(cfg):
    return cfg["data_root"] / "tags"


def count_hashtags(notes):
    """(hashtag table: most common spelling, n_notes; note_id -> that note's tags as written)."""
    per_note = {r.note_id: find_hashtags(r.text) for r in notes.itertuples()}
    n, spelling = Counter(), defaultdict(Counter)
    for tags in per_note.values():
        for h in tags:
            n[tag_key(h)] += 1
            spelling[tag_key(h)][h] += 1
    df = pd.DataFrame([(spelling[k].most_common(1)[0][0], c) for k, c in n.items()], columns=["hashtag", "n_notes"])
    return df.sort_values(["n_notes", "hashtag"], ascending=[False, True]).reset_index(drop=True), per_note


def cluster(docs, vecs, args):
    """BERTopic over precomputed vectors; returns (topic per doc, fitted model)."""
    # lazy imports: numba compiles on first import, ~10 s, and only this step needs it
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    from umap import UMAP

    # KB:DECISION (§12) BERTopic's defaults except min_samples (5, not = min_cluster_size, which leaves more outliers)
    # and a fixed random_state, so a re-run gives the same topics (UMAP then runs single-threaded; fine at ~2,600).
    model = BERTopic(
        embedding_model=None,   # vectors are passed in; nothing is downloaded
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                              metric="euclidean", cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words=sorted(ENGLISH_STOP_WORDS | EXTRA_STOP_WORDS),
                                         ngram_range=(1, 2), min_df=2),
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
        top_n_words=N_KEYWORDS,
    )
    topics, _ = model.fit_transform(docs, embeddings=vecs)
    return np.asarray(topics), model


def nearest_to_centre(vecs, idx, n):
    """Positions (into idx) of the n vectors closest to the topic's mean direction."""
    centre = vecs[idx].mean(axis=0)
    centre /= np.linalg.norm(centre) or 1.0
    return np.argsort(-(vecs[idx] @ centre))[:n]


def hashtag_name(label):
    """A model's label as a hashtag-ready name ("Home Repair" -> "home-repair"); "" if nothing usable is left."""
    name = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40].strip("-")
    return name if TAG_NAME.fullmatch(name) else ""


def label_topic(client, model, keywords, examples, state):
    from journal_rag.suggest_questions import ask
    passages = "\n\n".join(f"[{i + 1}] " + " ".join(t.split()[:EXAMPLE_WORDS]) for i, t in enumerate(examples))
    user = f"Keywords: {', '.join(keywords)}\n\nPassages:\n{passages}"
    for _ in range(ATTEMPTS):
        raw = ask(client, model, LABEL_SYSTEM, user, state, schema=LABEL_SCHEMA, temperature=0.0)
        try:
            out = json.loads(raw)
        except json.JSONDecodeError:
            continue
        label = hashtag_name(str(out.get("label", "")))
        if label:
            return label, " ".join(str(out.get("description", "")).split())[:200]
    return "", ""


def draft_vocabulary(table, hashtags):
    """Existing tags on MIN_NOTES+ notes first (most used first), then the named topics. A topic whose label is an
    existing tag (same tag_key) is merged into it; topics with the same label are merged; single-note topics are left
    out. An unnamed topic (--no-labels, or the model failed) becomes "topic N" with its keywords as the description;
    tag.py rejects that name, so it has to be renamed or dropped."""
    entries = {}
    for r in hashtags[hashtags["n_notes"] >= MIN_NOTES].itertuples():
        entries[tag_key(r.hashtag)] = {"name": r.hashtag, "description": "", "existing_notes": int(r.n_notes),
                                      "topics": []}
    keep = table[(table["topic"] >= 0) & (table["n_notes"] >= MIN_NOTES)].copy()
    unnamed = keep["label"] == ""
    keep.loc[unnamed, "label"] = "topic " + keep.loc[unnamed, "topic"].astype(str)
    keep.loc[unnamed, "description"] = "keywords: " + keep.loc[unnamed, "keywords"]
    new = []
    for label, grp in keep.groupby("label", sort=False):
        e = entries.get(tag_key(label))
        if e is None:
            e = entries[tag_key(label)] = {"name": label, "description": "", "topics": []}
            new.append(tag_key(label))
        e["description"] = e["description"] or grp["description"].iloc[0]
        e["topics"] += [int(t) for t in grp["topic"]]
        similar = grp[(grp["similar_share"] >= SIMILAR_SHARE) & (grp["similar_existing"].map(tag_key) != tag_key(label))]
        if len(similar) and "existing_notes" not in e:
            s = similar.iloc[0]
            e["similar_existing"] = f"{s['similar_existing']} (on {s['similar_share']:.0%} of this topic's notes)"
    ordered = [e for k, e in entries.items() if k not in new] + sorted((entries[k] for k in new), key=lambda e: e["name"])
    for e in ordered:
        if not e["topics"]:
            del e["topics"]
    return {"tags": ordered}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", nargs="+", default=["personal"], help="note kinds to cluster (default: personal)")
    ap.add_argument("--embed-model", help="embedder whose cached vectors to cluster (default: embed_model in config)")
    ap.add_argument("--min-cluster-size", type=int, default=MIN_CLUSTER_SIZE,
                    help=f"HDBSCAN: smallest topic, in chunks (default {MIN_CLUSTER_SIZE}); lower = more topics")
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES,
                    help=f"HDBSCAN: higher = more chunks left as outliers (default {MIN_SAMPLES})")
    ap.add_argument("--model", help="local Ollama model that names the topics (default: judge_model in config)")
    ap.add_argument("--no-labels", action="store_true", help="skip naming; topics.csv gets keywords only")
    args = ap.parse_args()

    cfg = load_config()
    if args.embed_model:
        cfg["embed_model"] = args.embed_model
    out_dir = tags_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    notes = pd.read_parquet(cfg["processed_dir"] / "notes.parquet", columns=["note_id", "text", "kind"])
    notes = notes[notes["kind"].isin(args.kinds)]
    hashtags, note_tags = count_hashtags(notes)
    hashtags.to_csv(out_dir / "hashtags.csv", index=False)
    # KB:PRIVACY counts only; the hashtags themselves are in hashtags.csv.
    print(f"existing tags: {len(hashtags)} distinct, {(hashtags['n_notes'] >= MIN_NOTES).sum()} on {MIN_NOTES}+ notes, "
          f"{sum(1 for t in note_tags.values() if t)} of {len(notes)} notes have one")

    from journal_rag.embed import load_or_build  # torch import; after the cheap steps
    chunks, vecs = load_or_build(cfg)
    keep = chunks["kind"].isin(args.kinds).to_numpy()
    chunks, vecs = chunks[keep].reset_index(drop=True), vecs[keep]
    if len(chunks) < 5 * args.min_cluster_size:
        sys.exit(f"only {len(chunks)} chunks of kinds {args.kinds}; too few to cluster.")
    # KB:DECISION (§12) keywords come from `text`, not `embed_text`: the title is repeated on every chunk of a note,
    # so a long note's title words would top its topic's keywords.
    # KB:LIMIT (§12) the vectors were made from text that still has its hashtags, so an existing tag pulls its notes
    # together; that helps the topics but inflates tag.py's recall on existing tags when hints are on.
    print(f"clustering {len(chunks)} chunks from {chunks['note_id'].nunique()} notes (kinds: {', '.join(args.kinds)})")
    topics, tm = cluster(chunks["text"].tolist(), vecs, args)
    chunks["topic"] = topics

    rows = []
    for t in sorted(set(topics)):
        idx = np.flatnonzero(topics == t)
        notes_in = chunks.loc[idx, "note_id"].value_counts()
        near = idx[nearest_to_centre(vecs, idx, N_EXAMPLES)] if t >= 0 else idx[:0]
        tag_counts = Counter(tag_key(h) for n in notes_in.index for h in note_tags.get(n, []))
        best, best_n = tag_counts.most_common(1)[0] if tag_counts else ("", 0)
        rows.append(dict(
            topic=int(t), n_chunks=len(idx), n_notes=len(notes_in),
            # KB:GOTCHA chunks overlap (overlap_tokens), so one long note can form a topic by itself; top_note_share
            # shows it, and draft_vocabulary skips topics from fewer than MIN_NOTES notes.
            top_note_share=round(notes_in.iloc[0] / len(idx), 3),
            keywords=", ".join(w for w, _ in (tm.get_topic(int(t)) or [])),
            similar_existing=next((h for h in hashtags["hashtag"] if tag_key(h) == best), ""),
            similar_share=round(best_n / len(notes_in), 3),
            example_chunk_ids=";".join(chunks.loc[near, "chunk_id"]),
            top_note_ids=";".join(notes_in.index[:5]),
            label="", description=""))
    table = pd.DataFrame(rows)

    label_model = None
    if not args.no_labels:
        import ollama

        from journal_rag.judge import unload_others
        from journal_rag.suggest_questions import ensure_local
        label_model = args.model or cfg.get("judge_model")
        if not label_model:
            sys.exit("no labelling model: set judge_model in config.yaml or pass --model (or --no-labels).")
        client = ollama.Client(timeout=300)
        ensure_local(client, label_model)
        unload_others(client, label_model)
        keep_awake()
        state = {"think_arg": True}
        by_id = chunks.set_index("chunk_id")["text"]
        todo = table[table["topic"] >= 0]
        print(f"naming {len(todo)} topics with {label_model}")
        for i, r in todo.iterrows():
            examples = [by_id[c] for c in r["example_chunk_ids"].split(";") if c]
            try:
                label, desc = label_topic(client, label_model, r["keywords"].split(", "), examples, state)
            except (Exception, KeyboardInterrupt) as e:
                sys.exit(f"\nstopped at topic {r['topic']}: {type(e).__name__} {e}\nre-run to start over.")
            table.loc[i, ["label", "description"]] = [label, desc]
            print(f"  topic {r['topic']:>3}  {'ok' if label else 'NO LABEL'}")   # KB:PRIVACY never the label itself

    table.to_csv(out_dir / "topics.csv", index=False)
    chunks[["chunk_id", "note_id", "topic"]].to_parquet(out_dir / "chunk_topics.parquet", index=False)
    meta = dict(chunks_file=chunks_path(cfg).name, embed_model=cfg["embed_model"], kinds=args.kinds,
                min_cluster_size=args.min_cluster_size, min_samples=args.min_samples, seed=SEED,
                label_model=label_model, n_chunks=len(chunks))
    (out_dir / "topics_meta.json").write_text(json.dumps(meta, indent=2))
    draft = draft_vocabulary(table, hashtags)
    with open(out_dir / "vocabulary_draft.yaml", "w") as f:
        f.write("# Draft from topics.py. Edit into vocabulary.yaml (same folder): rename, merge, drop, add tags.\n"
                "# Names must work as inline hashtags (a letter, then letters, digits, - or _).\n"
                "# Entries with existing_notes are tags already in your notes; give them a description.\n"
                "# similar_existing: the existing tag most common in that topic's notes; merge the two if they mean\n"
                "# the same, by adding the topic ids to the existing tag's `topics`.\n"
                "# `topics` (ids in topics.csv) is optional; tag.py uses it to hint which tags the clusters suggest.\n"
                "# tag.py reads only name, description and topics.\n")
        yaml.safe_dump(draft, f, sort_keys=False, allow_unicode=True, width=120)

    real = table[table["topic"] >= 0]
    outliers = int((topics == -1).sum())
    n_existing = sum("existing_notes" in e for e in draft["tags"])
    merged = sum("existing_notes" in e and "topics" in e for e in draft["tags"])
    print(f"\ntopics: {len(real)}  (sizes min/median/max {real['n_chunks'].min()} / {int(real['n_chunks'].median())}"
          f" / {real['n_chunks'].max()} chunks)")
    print(f"outliers: {outliers} chunks ({outliers / len(chunks):.0%}), in no topic")
    print(f"topics from fewer than {MIN_NOTES} notes: {(real['n_notes'] < MIN_NOTES).sum()} (left out of the draft)")
    print(f"draft vocabulary: {len(draft['tags'])} tags ({n_existing} existing, {merged} of them matched by a topic's "
          f"name; {len(draft['tags']) - n_existing} new from topics)")
    print(f"files in {out_dir}: topics.csv, chunk_topics.parquet, hashtags.csv, vocabulary_draft.yaml")


if __name__ == "__main__":
    main()
