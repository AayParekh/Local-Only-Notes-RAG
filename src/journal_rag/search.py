import argparse
import re

import numpy as np
from rank_bm25 import BM25Okapi
import snowballstemmer

from journal_rag.config import load_config
from journal_rag.embed import embed_query, load_index
from journal_rag.rerank import rerank

# KB:SPEC (§5.4) BM25 tokens are lowercase alphanumerics; optional Snowball stemming (`bm25_stem`).
# KB:LIMIT no stopword removal yet, so common words in a question can pull in unrelated chunks.
TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = snowballstemmer.stemmer("english")
# KB:GOTCHA keyed by id(chunks): valid only while the same DataFrame object lives; evaluate/sweep must reuse one `chunks`.
_bm25_cache = {}

# This is for BM25. Lowercases the text and pulls out the separate words, optionally stemming them. Returns a list of words.
def tokenize(text, stem):
    words = TOKEN.findall(text.lower())
    return _stemmer.stemWords(words) if stem else words
    # if stemp = True, then stem the words (squats -> squat).

# Build the keyword index (the entire dictionary from my notes) once from each chunk's embed_text, and cache it. 
# Return the BM25 object for the chunks.
def get_bm25(chunks, stem):
    key = (id(chunks), stem)
    if key not in _bm25_cache:
        _bm25_cache[key] = BM25Okapi([tokenize(t, stem) for t in chunks["embed_text"]])
    return _bm25_cache[key]

# Return the best n chunks by score, optionally only those with positive scores. Returns a list of chunk indices.
def top_ids(scores, n, positive_only=False):
    out = []
    for i in np.argsort(-scores)[:n]:
        if np.isfinite(scores[i]) and (not positive_only or scores[i] > 0):
            out.append(int(i))
    return out

# Reciprocal Rank Fusion (RRF) for combining multiple ranked lists. Returns a list of (index, score) pairs sorted by score.
# KB:DECISION (§5.4) fuse ranks, not scores: cosine and BM25 scores are not comparable.
def rrf(rankings, k):
    fused = {}
    for ids in rankings:
        for rank, i in enumerate(ids, 1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank) 
            # rank() is the position of the item in the ranked list, starting from 1. The score is 1 / (k + rank), so higher-ranked items get higher scores. 
            # Per a lecture, k is a smoothing constant that prevents the top-ranked item from dominating the score. The default k=60 is from the lecture slides.
    return sorted(fused.items(), key=lambda x: -x[1])


# Search the chunks for the question, returning a list of (index, score) pairs
# KB:SPEC (§5.4) collapse=True keeps the best chunk per note (for scoring); collapse=False keeps every chunk (for generation).
# KB:SPEC (§5.5) with cfg rerank_on, rerank.py re-orders the fused candidates before the top_k cut; scores then come from the cross-encoder.
# KB:GOTCHA the score scale depends on `method` (cosine, BM25, or RRF), so compare scores only within one method.
def search(question, cfg, model, chunks, vecs, top_k=5, kinds=None,
           collapse=True, method=None):
    method = method or cfg["search_method"]
    n = cfg["k_candidates"]
    mask = (chunks["kind"].isin(kinds).to_numpy() if kinds
            else np.ones(len(chunks), dtype=bool))

    dense = bm25 = None
    if method in ("dense", "hybrid"):
        dense = np.where(mask, vecs @ embed_query(model, question, cfg["embed_model"]), -np.inf)
    if method in ("bm25", "hybrid"):
        stem = cfg["bm25_stem"]
        raw = get_bm25(chunks, stem).get_scores(tokenize(question, stem))
        bm25 = np.where(mask, raw, -np.inf)

    if method == "dense":
        ranked = [(i, float(dense[i])) for i in top_ids(dense, n)]
    elif method == "bm25":
        ranked = [(i, float(bm25[i])) for i in top_ids(bm25, n, positive_only=True)] # A score of 0 means "no keyword overlap"
    else:
        ranked = rrf([top_ids(dense, n), top_ids(bm25, n, positive_only=True)], cfg["rrf_k"])
    if cfg.get("rerank_on"):
        ranked = rerank(question, ranked, chunks, cfg)

    hits, seen = [], set()
    for i, s in ranked:
        if collapse:
            nid = chunks.at[i, "note_id"]
            if nid in seen:
                continue
            seen.add(nid)
        hits.append((int(i), float(s)))
        if len(hits) == top_k:
            break
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--kinds", nargs="*", default=None)
    ap.add_argument("--method", choices=["dense", "bm25", "hybrid"], default=None)
    ap.add_argument("--no-collapse", action="store_true")
    ap.add_argument("--chars", type=int, default=300)
    args = ap.parse_args()

    cfg = load_config()
    model, chunks, vecs = load_index(cfg)
    hits = search(args.question, cfg, model, chunks, vecs, args.k, args.kinds,
                  collapse=not args.no_collapse, method=args.method)
    print("method used:", args.method or cfg["search_method"])
    # KB:PRIVACY (§2) titles and chunk ids are printed regardless of --chars; --chars 0 only hides the passage text.
    for rank, (i, score) in enumerate(hits, 1):
        row = chunks.loc[i]
        print(f"\n[{rank}] {score:.4f} | {row['kind']} | {row['title']} | {row['chunk_id']}")
        if args.chars:
            print("    " + " ".join(row["text"].split())[:args.chars])


if __name__ == "__main__":
    main()