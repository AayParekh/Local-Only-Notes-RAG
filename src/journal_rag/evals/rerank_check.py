"""rerank_check.py - would re-ranking the search results get more answers into what is sent? (§7, gate)

Context recall only: no answers are written or judged. Run it yourself, on dev:
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.rerank_check                                  # Ollama model grades
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.rerank_check --reranker Qwen/Qwen3-Reranker-0.6B   # dedicated one
Prints ids, counts and scores only.

Ollama grader (default: the answer model): ~2,400 calls (79 questions x 30 passages); grades are cached per question,
chunk, model and prompt in <data>/eval/rerank_check/, so a stopped run continues where it stopped.
Dedicated reranker (--reranker, a sentence-transformers cross-encoder): reads the question with each chunk's
embed_text (title + text), as rerank.py does; ~2 s per question, nothing cached. First use downloads the model: run
that once without HF_HUB_OFFLINE=1.

The model grades each of the top 30 search results 0-3 for the question (pointwise, one passage per call, the question
before the passage so the shared prefix stays in Ollama's cache). The top k_final by grade are kept, search order
breaking ties, so an all-equal grading changes nothing. Re-ranking the top 20 uses the same grades.

Read: context recall (every key phrase in what the prompt version in config.yaml sends, built by
generate.assemble_context: for a question the v5 run routed to list, the top chunk's whole note plus the other chunks)
of today's search order against each re-ranked pool, overall, by question source and by the v5 run's router label, with the questions gained and lost;
the pool's own recall (the most any re-ranking of it can reach); seconds per graded passage.
"""
import argparse
import csv
import hashlib
import json
import statistics
import time

import ollama
import pandas as pd

from journal_rag.config import keep_awake, load_config, PER_QUESTION_DIR
from journal_rag.core.embed import load_index
from journal_rag.core.generate import assemble_context
from journal_rag.core.llm import ask, ensure_local
from journal_rag.core.search import search
from journal_rag.evals.evaluate import load_questions, phrases_of
from journal_rag.evals.judge import slug
from journal_rag.evals.prep_questions import UNANSWERABLE
from journal_rag.evals.textnorm import phrase_in

V5_RUN = "20261202T213142"
POOLS = (20, 30)

# KB:DECISION (§7 re-rank gate) graded 0-3 with a fixed JSON format, as the router does; token probabilities would give
# fewer ties but tie the check to a newer Ollama feature. The grades say what a passage is for, not how similar it is.
SYSTEM = """You help search a person's private notes. You see a question and one passage from the notes.
Grade how useful the passage is for answering the question:

3 - states the answer, or part of it (one item of a list the question asks for counts).
2 - about the same specific thing as the question and likely to help, but does not state the answer.
1 - same general topic, but does not help answer this question.
0 - unrelated.

Judge only this passage. Reply with JSON only."""
# KB:DECISION (§7 re-rank gate) the dedicated reranker's task instruction, for models that take one (Qwen3-Reranker's
# default is web search). Fixed before the first run on real questions.
CE_INSTRUCTION = "Given a question a person asks about their own private notes, retrieve passages from the notes that answer it"
SCHEMA = {"type": "object", "properties": {"score": {"type": "integer", "enum": [0, 1, 2, 3]}}, "required": ["score"]}
PROMPT_SHA = hashlib.sha256((SYSTEM + json.dumps(SCHEMA)).encode()).hexdigest()[:12]


def grade(client, model, question, passage, state):
    """The model's 0-3 grade for one passage, or None if the reply does not parse."""
    raw = ask(client, model, SYSTEM, f"QUESTION: {question}\n\nPASSAGE:\n{passage}", state, schema=SCHEMA,
              temperature=0.0)
    try:
        score = json.loads(raw).get("score")
    except (json.JSONDecodeError, AttributeError):
        return None
    return score if score in (0, 1, 2, 3) else None


def rerank(hits, grades, pool, k):
    """The top k of the first `pool` hits by grade; sorted() is stable, so search order breaks ties. None counts as 0."""
    return sorted(hits[:pool], key=lambda i: -(grades.get(i) or 0))[:k]


def load_cache(path):
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {(r.id, r.chunk_id): (int(r.score) if r.score != "" else None) for r in df.itertuples()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="Ollama grading model (default: llm_model, the answer model already in memory)")
    ap.add_argument("--reranker", metavar="HF_MODEL", help="a dedicated cross-encoder instead of an Ollama grader")
    ap.add_argument("--routes-from", default=V5_RUN, metavar="RUN_ID",
                    help=f"answer run whose router labels and sources split the results (default: v5 run {V5_RUN})")
    args = ap.parse_args()

    cfg = load_config()
    original = cfg["questions_file"]
    q = load_questions(original.with_name("questions_clean.csv"), original)
    q = q[(q["split"] == "dev") & (q["category"] != UNANSWERABLE)]
    q = q[[bool(phrases_of(r)) for r in q.itertuples()]]
    meta = pd.read_csv(PER_QUESTION_DIR / f"{args.routes_from}.csv", dtype=str, keep_default_na=False).set_index("id")
    k, top = cfg["k_final"], max(POOLS)

    if args.reranker:
        from sentence_transformers import CrossEncoder  # lazy, as in rerank.py
        ce = CrossEncoder(args.reranker, device="mps")
        prompt = {"prompt": CE_INSTRUCTION} if getattr(ce, "prompts", None) else {}
        print(f"{len(q)} answerable dev questions with phrases; re-ranking the top {top} with {args.reranker}"
              f"{' (task instruction set)' if prompt else ''}, k_final {k}, prompt version {cfg['prompt_version']}")
    else:
        model = args.model or cfg["llm_model"]
        client = ollama.Client(timeout=180)
        ensure_local(client, model)
        cache_path = cfg["data_root"] / "eval" / "rerank_check" / f"{slug(model)}_{PROMPT_SHA}.csv"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = load_cache(cache_path)
        print(f"{len(q)} answerable dev questions with phrases; grading the top {top} with {model} "
              f"(prompt {PROMPT_SHA}; {len(cache)} grades cached), k_final {k}, prompt version {cfg['prompt_version']}")
    embedder, chunks, vecs = load_index(cfg)
    keep_awake()

    state, per_passage, per_question, rows = {"think_arg": True}, [], [], []
    f = None if args.reranker else open(cache_path, "a", newline="")
    try:
        if f is not None:
            out = csv.writer(f)
            if f.tell() == 0:
                out.writerow(["id", "chunk_id", "score"])
        for n, r in enumerate(q.itertuples(), 1):
            hits = [i for i, _ in search(r.question, cfg, embedder, chunks, vecs, top_k=top, collapse=False)]
            if args.reranker:
                t0 = time.perf_counter()
                scores = ce.predict([(r.question, chunks.at[i, "embed_text"]) for i in hits], batch_size=16, **prompt)
                per_question.append(time.perf_counter() - t0)
                grades = {i: float(x) for i, x in zip(hits, scores)}
            else:
                grades = {}
                for i in hits:
                    key = (r.id, chunks.at[i, "chunk_id"])
                    if key not in cache:
                        t0 = time.perf_counter()
                        cache[key] = grade(client, model, r.question, chunks.at[i, "text"], state)
                        per_passage.append(time.perf_counter() - t0)
                        out.writerow([*key, "" if cache[key] is None else cache[key]])
                    grades[i] = cache[key]
                f.flush()
            keys = phrases_of(r)
            m = meta.loc[r.id] if r.id in meta.index else {}
            label = "list" if m.get("route", "") == "list" else ""

            # KB:GOTCHA score what is sent, not the top chunks: a list-routed question gets the top chunk's whole note
            # as passage [1] (the first version of this check scored chunks only and counted list losses that were not).
            def sent(order):
                _, passages, _ = assemble_context(cfg, chunks, [(i, 0.0) for i in order[:k]], label)
                return all(phrase_in(x, "\n\n".join(passages)) for x in keys)

            def in_pool(p):
                return all(phrase_in(x, "\n\n".join(chunks.at[i, "text"] for i in hits[:p])) for x in keys)

            rows.append(dict(id=r.id, source=m.get("source", "") or "?", group="list" if label else "not list",
                             unparsed=sum(g is None for g in grades.values()), today=sent(hits),
                             **{f"re-rank top {p}": sent(rerank(hits, grades, p, k)) for p in POOLS},
                             **{f"in top {p}": in_pool(p) for p in POOLS}))
            if n % 10 == 0 or n == len(q):
                print(f"  {n}/{len(q)} questions")
    finally:
        if f is not None:
            f.close()

    df = pd.DataFrame(rows)
    groups = [("all", df)] + [(f"{s}", df[df["source"] == s]) for s in sorted(df["source"].unique())] \
        + [(g, df[df["group"] == g]) for g in ("not list", "list")]
    print(f"\ncontext recall: every key phrase in what is sent (groups: all, by source, by v5 router label)")
    print(f"{'':<16}" + "".join(f"{g} (n {len(d)})".rjust(17) for g, d in groups) + "   against today: gained / lost")
    for col in ["today", *(f"re-rank top {p}" for p in POOLS), *(f"in top {p}" for p in POOLS)]:
        cells = "".join(f"{df.loc[d.index, col].mean():>17.1%}" for _, d in groups)
        diff = ""
        if col.startswith("re-rank"):
            gained = ", ".join(df.loc[df[col] & ~df["today"], "id"]) or "-"
            lost = ", ".join(df.loc[~df[col] & df["today"], "id"]) or "-"
            diff = f"   + {gained}   - {lost}"
        print(f"{col:<16}{cells}{diff}")
    print("  'in top N' = every phrase somewhere in the top N chunks: the most re-ranking that pool can reach for")
    print("  questions not routed to list; list-routed ones also get a whole note, so their rows can exceed it")
    if not args.reranker:
        print(f"unparsed grades: {df['unparsed'].sum()} of {len(df) * top} (counted as 0)")
    if per_passage:
        s = statistics.median(per_passage)
        print(f"speed: median {s:.2f} s per graded passage, so about {s * POOLS[0]:.0f} s added per question "
              f"at a pool of {POOLS[0]} and {s * POOLS[1]:.0f} s at {POOLS[1]} ({len(per_passage)} graded this run)")
    if per_question:
        print(f"speed: median {statistics.median(per_question):.2f} s per question to score the top {top} "
              f"(first one {per_question[0]:.1f} s, warm-up)")


if __name__ == "__main__":
    main()
