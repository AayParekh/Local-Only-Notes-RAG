# Pull random chunks from the database, re-embed them. 
# Then use a sentence from each chunk as a query and check that the chunk is retrieved. 
# This is a sanity check for the embedding model and the embedding code.

# KB:SPEC (§5.3) run after every re-chunk or model change. Structure + alignment are hard checks (exit 1 on failure).
# KB:LIMIT self-retrieval is a plumbing check only (55% rank-1 / 72% top-5 on 99 chunks); do not tune against it.

import argparse
import sys

import numpy as np

from journal_rag.config import load_config
from journal_rag.core.chunk import SENT_SPLIT
from journal_rag.core.embed import embed_documents, embed_query, load_index


# Pull a sentence from the middle of the text, ignoring very short sentences. 
# Return None if there are no long enough sentences.
def middle_sentence(text, min_words=8):
    sents = [s for s in SENT_SPLIT.split(text) if len(s.split()) >= min_words]
    return sents[len(sents) // 2] if sents else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="chunks to test")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    model, chunks, vecs = load_index(cfg)
    name = cfg["embed_model"]
    note_ids = chunks["note_id"].to_numpy()
    rng = np.random.default_rng(args.seed)
    failures = []

    def report(ok, msg, hard=True):
        tag = "PASS" if ok else ("FAIL" if hard else "WARN")
        print(f"[{tag}] {msg}")
        if not ok and hard:
            failures.append(msg)

    print(f"== embedding check: {name}, {len(chunks)} chunks ==")

    # 1. Structure: one finite, unit-length vector per chunk
    norms = np.linalg.norm(vecs, axis=1)
    report(vecs.shape[0] == len(chunks) and vecs.ndim == 2,
           f"one vector per chunk: {vecs.shape}")
    report(bool(np.isfinite(vecs).all()), "no NaN or infinite values")
    report(bool(np.abs(norms - 1).max() < 1e-3),
           f"unit length (norm range {norms.min():.4f} to {norms.max():.4f})")

    # 2. Alignment: re-embed random chunks and compare with the stored vectors
    idx = rng.choice(len(chunks), min(20, len(chunks)), replace=False)
    fresh = embed_documents(model, name, chunks.loc[idx, "embed_text"].tolist())
    sims = (fresh * vecs[idx]).sum(axis=1)
    report(bool(sims.min() > 0.99),
           f"stored vectors match fresh re-embedding (min similarity {sims.min():.4f})")

    # 3. Self-retrieval: use a sentence from a chunk as the question
    # KB:GOTCHA "dup_aware" forgives rank > 1 when the top hit contains the same sentence (overlap/duplicate chunks).
    results = []
    for i in rng.choice(len(chunks), min(args.n, len(chunks)), replace=False):
        s = middle_sentence(chunks.loc[i, "text"])
        if s is None:
            continue
        scores = vecs @ embed_query(model, s, name)
        order = np.argsort(-scores)
        ranked_notes = note_ids[order]
        rank = int(np.argmax(ranked_notes == note_ids[i])) + 1
        top = int(order[0])
        results.append({
            "words": len(s.split()),
            "strict": rank == 1,
            "dup_aware": rank == 1 or s in chunks.loc[top, "text"],
            "top5": rank <= 5,
        })

    print(f"\nself-retrieval on {len(results)} chunks (seed {args.seed}):")
    for label, keep in [("all", lambda r: True),
                        ("short sentence (<20 words)", lambda r: r["words"] < 20),
                        ("long sentence (>=20 words)", lambda r: r["words"] >= 20)]:
        sub = [r for r in results if keep(r)]
        if not sub:
            continue
        n = len(sub)
        print(f"  {label:28s} n={n:3d}  rank1 {sum(r['strict'] for r in sub) / n:4.0%}"
              f"  rank1 (dup-aware) {sum(r['dup_aware'] for r in sub) / n:4.0%}"
              f"  in top 5 {sum(r['top5'] for r in sub) / n:4.0%}")

    long_ = [r for r in results if r["words"] >= 20]
    if long_:
        rate = sum(r["dup_aware"] for r in long_) / len(long_)
        report(rate >= 0.9, f"long-sentence rank-1 rate {rate:.0%} (threshold 90% is my guess)",
               hard=False)

    dup = int(chunks["text"].duplicated(keep=False).sum())
    print(f"\nchunks whose exact text appears more than once: {dup}")

    if failures:
        print(f"\n{len(failures)} hard check(s) failed")
        sys.exit(1)
    print("\nall hard checks passed")


if __name__ == "__main__":
    main()