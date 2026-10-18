"""evaluate.py - score retrieval (and, with --answers, generated answers) on questions_clean.csv.

Reads the cleaned file written by prep_questions.py (next to the questions file named in config.yaml),
never the original. Run it yourself on your laptop:
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evaluate                       # dev split, retrieval only
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evaluate --set search_method=dense --kinds personal
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evaluate --answers             # slow, ~20 s per question
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evaluate --split holdout --confirm-holdout   # once, at the end

Retrieval is scored at note level on the top 50 notes. Unanswerable questions are skipped there.
`needs` column (required, any | all) says what a question needs from its gold notes (answer_note_ids):
    any  one gold note is enough: recall@k is 1 if any gold note is in the top k, else 0
    all  every gold note is needed: recall@k is the fraction of gold notes in the top k
MRR is 1 / rank of the first gold note found (0 if none in the top 50), whatever `needs` says.
Context recall (no model, answerable questions): the top k_final chunks are what generation would send; a question
counts if every phrase of its expected_answer (split on |) appears in them. It tells "the answer never reached the
model" from "the model ignored it", and set k_final=50 gives the most any re-ranking of the candidates could reach.
It also reports how many questions have all their phrases in the gold notes' own text: when that is below 100%, some
phrases are worded differently from the notes, and no retrieval change can raise context recall past that share.
An `all` question with more than 5 gold notes cannot reach 100% recall@5, so it is left out of the
recall@5 averages and reported at recall@20 and recall@50 instead.

Privacy: prints ids, counts and scores only. last_run.csv (ids and ranks) and answers_last.csv (the
model's replies) go to the private data folder; eval/results.csv and eval/per_question/<run_id>.csv have
settings, ids and scores, no text. compare.py pairs the per-question files to test differences.
"""
import argparse
from collections import defaultdict
import hashlib
import sys

import pandas as pd
import yaml

from journal_rag.config import (
    git_commit,
    load_config,
    LOGGED_KEYS,
    PER_QUESTION_DIR,
    RESULTS_PATH,
)
from journal_rag.embed import load_index
from journal_rag.generate import answer_question
from journal_rag.prep_questions import KEY_SEP, UNANSWERABLE
from journal_rag.search import search
from journal_rag.textnorm import phrase_in

K_HEADLINE = 5          # the recall cutoff the spec's thresholds use
K_WIDE = (20, 50)       # cutoffs for questions whose gold set cannot fit in the top 5
K_MAX = max(K_WIDE)     # notes scored per question (spec: top 50 candidates)
NEEDS = ("any", "all")
REQUIRED_COLS = ["id", "question", "category", "answer_note_ids", "split", "needs"]


def apply_overrides(cfg, pairs):
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or key not in cfg:
            sys.exit(f"--set {pair!r}: expected key=value with a key from config.yaml")
        cfg[key] = yaml.safe_load(value)   # same typing as config.yaml: true, 400, hybrid, ...


def load_questions(path, original):
    if not path.exists():
        sys.exit(f"{path.name} not found next to the questions file. Run prep_questions first.")
    if original.exists() and original.stat().st_mtime > path.stat().st_mtime:
        print(f"WARNING: {original.name} is newer than {path.name}; re-run prep_questions to refresh it.",
              file=sys.stderr)
    q = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    q.columns = [c.strip() for c in q.columns]
    missing = [c for c in REQUIRED_COLS if c not in q.columns]
    if missing:
        sys.exit(f"{path.name} is missing columns: {missing} (found: {list(q.columns)})")
    if "key_phrases" not in q.columns and "expected_answer" not in q.columns:
        sys.exit(f"{path.name} needs a key_phrases or expected_answer column to score answers")
    q["needs"] = q["needs"].str.strip().str.lower()
    answerable = q["category"] != UNANSWERABLE
    bad = q["id"][answerable & ~q["needs"].isin(NEEDS)].tolist()
    if bad:
        sys.exit(f"needs must be any or all on answerable questions; fix: {', '.join(bad)}")
    return q


def rank_metrics(need, gold, ranked):
    """Recall at each cutoff and MRR for one question. ranked is the list of note ids, best first."""
    pos = {n: i for i, n in enumerate(ranked, 1)}
    gold_ranks = [pos.get(g) for g in gold]
    out = {"gold_ranks": ";".join("-" if r is None else str(r) for r in gold_ranks)}
    for k in (K_HEADLINE, *K_WIDE):
        hits = sum(r is not None and r <= k for r in gold_ranks)
        out[f"recall{k}"] = float(hits > 0) if need == "any" else hits / len(gold)
    found = [r for r in gold_ranks if r is not None]
    out["mrr"] = 1 / min(found) if found else 0.0
    return out


def score_retrieval(q, cfg, model, chunks, vecs, kinds):
    rows = []
    for r in q[q["category"] != UNANSWERABLE].itertuples():
        gold = [n for n in r.answer_note_ids.split(";") if n]
        hits = search(r.question, cfg, model, chunks, vecs, top_k=K_MAX, kinds=kinds)
        ranked = [chunks.at[i, "note_id"] for i, _ in hits]
        rows.append(dict(id=r.id, category=r.category, split=r.split, need=r.needs, n_gold=len(gold),
                         # KB:LIMIT ceiling = best possible recall@5; below 100% means recall@5 is not comparable
                         ceiling_limited=r.needs == "all" and len(gold) > K_HEADLINE,
                         **rank_metrics(r.needs, gold, ranked)))
    return pd.DataFrame(rows)


def phrases_of(r):
    # KB:DECISION (§5.7) without a key_phrases column, expected_answer holds the phrases: split on | and ALL must appear.
    # On 42 hand-reviewed replies the whole cell as one phrase passed 6/22 correct ones, all phrases 14/22, any phrase 18/22 (+2 partial).
    raw = r.key_phrases if hasattr(r, "key_phrases") else r.expected_answer
    return [k for k in raw.split(KEY_SEP) if k.strip()]


def score_context(q, cfg, model, chunks, vecs, kinds):
    """Per answerable question: are the expected phrases in the k_final chunks generation would send?"""
    rows = []
    for r in q[q["category"] != UNANSWERABLE].itertuples():
        keys = phrases_of(r)
        hits = search(r.question, cfg, model, chunks, vecs, top_k=cfg["k_final"], kinds=kinds, collapse=False)
        sent = "\n\n".join(chunks.at[i, "text"] for i, _ in hits)
        found = [phrase_in(k, sent) for k in keys]
        gold = [n for n in r.answer_note_ids.split(";") if n]
        gold_text = "\n\n".join(chunks.loc[chunks["note_id"].isin(gold), "text"])
        rows.append(dict(id=r.id, category=r.category, ctx_all=float(all(found)) if keys else float("nan"),
                         ctx_cov=sum(found) / len(keys) if keys else float("nan"),
                         gold_all=float(all(phrase_in(k, gold_text) for k in keys)) if keys else float("nan")))
    return pd.DataFrame(rows)


def answer_ok(reply, category, keys):
    not_found = "NOT FOUND" in reply.upper()
    if category == UNANSWERABLE:
        return not_found
    return not not_found and all(phrase_in(k, reply) for k in keys)


def score_answers(q, cfg, model, chunks, vecs, kinds):
    rows = []
    for r in q.itertuples():
        keys = phrases_of(r)
        reply, _, _, problems = answer_question(r.question, cfg, model, chunks, vecs, kinds=kinds)
        ok = answer_ok(reply, r.category, keys)
        print(f"  {r.id:<8}{'correct' if ok else 'WRONG':<9}citations {'ok' if not problems else 'FLAGGED'}")
        rows.append(dict(id=r.id, category=r.category, split=r.split, correct=ok,
                         citations_ok=not problems, answer=reply))
    return pd.DataFrame(rows)


def by_category(df, col, mask=None):
    """Mean of col per category (over rows where mask is true), as {category: value or None}."""
    sub = df if mask is None else df[mask]
    means = sub.groupby("category")[col].mean()
    return {c: (float(means[c]) if c in means.index else None) for c in sorted(df["category"].unique())}


def fmt(x):
    return "   -  " if x is None or pd.isna(x) else f"{x:6.1%}"


def append_result(row):
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    new = pd.DataFrame([{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}])
    if RESULTS_PATH.exists():   # categories differ between question files, so columns can change
        new = pd.concat([pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False), new], ignore_index=True)
    new.to_csv(RESULTS_PATH, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    ap.add_argument("--confirm-holdout", action="store_true", help="required for --split holdout or all")
    ap.add_argument("--kinds", nargs="*", default=None, help="e.g. personal (default: all kinds)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config.yaml key for this run (repeatable)")
    ap.add_argument("--answers", action="store_true", help="also generate and score answers (slow)")
    ap.add_argument("--verbose", action="store_true", help="one line per question (ids and scores)")
    args = ap.parse_args()
    if args.split != "dev" and not args.confirm_holdout:
        sys.exit("The holdout is run once, at the end. Add --confirm-holdout if this is that run.")

    cfg = load_config()
    apply_overrides(cfg, args.set)
    original = cfg["questions_file"]
    path = original.with_name("questions_clean.csv")   # KB:SPEC (§5.7) prep_questions writes it here
    q = load_questions(path, original)
    q_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:12]   # same hash prep_questions prints
    if args.split != "all":
        q = q[q["split"] == args.split]
    if q.empty:
        sys.exit(f"no questions in split {args.split!r}")

    print(f"questions : {path.name}  (sha256 {q_hash}), split {args.split}, {len(q)} questions")
    print("config    : " + ", ".join(f"{k}={cfg[k]}" for k in LOGGED_KEYS)
          + f", kinds={'+'.join(args.kinds) if args.kinds else 'all'}")
    model, chunks, vecs = load_index(cfg)

    ret = score_retrieval(q, cfg, model, chunks, vecs, args.kinds)
    ret.to_csv(cfg["data_root"] / "last_run.csv", index=False)
    normal = ~ret["ceiling_limited"]
    capped = ret[ret["ceiling_limited"]]

    print(f"\nRETRIEVAL (note level, top {K_MAX}; unanswerable skipped)")
    print(f"  recall@{K_HEADLINE}  {fmt(ret.loc[normal, f'recall{K_HEADLINE}'].mean())}   over {normal.sum()} questions"
          + (f"   (left out, ceiling below 100%: {', '.join(capped['id'])})" if len(capped) else ""))
    print(f"  MRR       {ret['mrr'].mean():6.3f}   over {len(ret)} questions")
    for _, r in capped.iterrows():
        print(f"  {r['id']:<8}  needs all of {r['n_gold']} notes (max recall@5 {K_HEADLINE / r['n_gold']:.0%}): "
              + ", ".join(f"recall@{k} {r[f'recall{k}']:.0%}" for k in K_WIDE))
    r5 = by_category(ret, f"recall{K_HEADLINE}", normal)
    mrr = by_category(ret, "mrr")
    n_cat = ret.groupby("category").size()
    ctx = score_context(q, cfg, model, chunks, vecs, args.kinds)
    ctx_cat = by_category(ctx, "ctx_all")
    print(f"\nCONTEXT (the top {cfg['k_final']} chunks generation would send; expected_answer phrases found in them)")
    print(f"  all phrases present  {fmt(ctx['ctx_all'].mean())}   over {ctx['ctx_all'].notna().sum()} questions")
    print(f"  phrases found (mean) {fmt(ctx['ctx_cov'].mean())}")
    print(f"  all phrases in the gold notes themselves {fmt(ctx['gold_all'].mean())}   (the most context recall can reach)")
    print(f"\n  {'category':<13}{'n':>3}  recall@{K_HEADLINE}     MRR  context")
    for c in r5:
        print(f"  {c:<13}{n_cat[c]:>3}  {fmt(r5[c])}  {mrr[c]:6.3f}  {fmt(ctx_cat.get(c))}")
    if args.verbose:
        print("\nPER QUESTION  (id, category, needs, gold notes, ranks of gold notes, recall@5, mrr)")
        for _, r in ret.iterrows():
            print(f"  {r['id']:<8}{r['category']:<13}{r['need']:<5}{r['n_gold']:>3}  {r['gold_ranks']:<22}"
                  f"{r[f'recall{K_HEADLINE}']:5.2f}{r['mrr']:7.3f}")

    now = pd.Timestamp.now()
    run_id = now.strftime("%Y%m%dT%H%M%S")   # names this run's per-question file; sweeps run one at a time
    row = dict(timestamp=now.isoformat(timespec="seconds"), run_id=run_id, commit=git_commit(),
               split=args.split, kinds="+".join(args.kinds) if args.kinds else "all",
               **{k: cfg[k] for k in LOGGED_KEYS}, questions_sha=q_hash, n_questions=len(q),
               n_retrieval=len(ret), **{f"recall{K_HEADLINE}": ret.loc[normal, f"recall{K_HEADLINE}"].mean()},
               n_recall5=int(normal.sum()), mrr=ret["mrr"].mean(), n_capped=len(capped))
    for k in K_WIDE:
        row[f"capped_recall{k}"] = capped[f"recall{k}"].mean() if len(capped) else None
    for c in r5:
        row[f"recall{K_HEADLINE}_{c}"] = r5[c]
        row[f"mrr_{c}"] = mrr[c]
    row.update(context_all=ctx["ctx_all"].mean(), context_cov=ctx["ctx_cov"].mean(), context_gold=ctx["gold_all"].mean(),
               n_context=int(ctx["ctx_all"].notna().sum()))

    if args.answers:
        print(f"\nANSWERS ({len(q)} questions, ~20 s each)")
        ans = score_answers(q, cfg, model, chunks, vecs, args.kinds)
        ans.to_csv(cfg["data_root"] / "answers_last.csv", index=False)
        (cfg["data_root"] / "answers").mkdir(exist_ok=True)   # kept per run: review_answers pairs verdicts with a run_id
        ans.to_csv(cfg["data_root"] / "answers" / f"{run_id}.csv", index=False)
        acc = by_category(ans, "correct")
        # KB:LIMIT (§5.7) upper bound: a hedged reply that contains the key phrases still counts, and any reply
        # containing NOT FOUND passes an unanswerable question. Read answers_last.csv yourself.
        print(f"\n  answer accuracy {fmt(ans['correct'].mean())} over {len(ans)}; "
              f"citation check passed {fmt(ans['citations_ok'].mean())}")
        for c, v in acc.items():
            print(f"  {c:<13}{(ans['category'] == c).sum():>3}  {fmt(v)}")
        row.update(answer_acc=ans["correct"].mean(), citations_ok=ans["citations_ok"].mean(), n_answers=len(ans),
                   **{f"answer_acc_{c}": v for c, v in acc.items()})

    # KB:PRIVACY ids and numbers only, so this file is safe to commit. `counted` = in the recall@5 average (see ceiling rule above).
    per_q = ret[["id", "category", f"recall{K_HEADLINE}", "mrr"]].assign(counted=normal)
    per_q = per_q.merge(ctx[["id", "ctx_all", "ctx_cov", "gold_all"]], on="id", how="left")
    if args.answers:
        per_q = per_q.merge(ans[["id", "correct"]], on="id", how="outer")   # answers also cover unanswerable questions
    PER_QUESTION_DIR.mkdir(parents=True, exist_ok=True)
    per_q.to_csv(PER_QUESTION_DIR / f"{run_id}.csv", index=False)
    append_result(row)
    print(f"\nlogged to {RESULTS_PATH}; per-question scores in {PER_QUESTION_DIR / (run_id + '.csv')}; "
          f"ranks in {cfg['data_root'].name}/last_run.csv")


if __name__ == "__main__":
    main()
