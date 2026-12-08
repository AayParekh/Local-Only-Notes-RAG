"""evaluate.py - score retrieval (and, with --answers, generated answers) on questions_clean.csv.

Reads the cleaned file written by prep_questions.py (next to the questions file named in config.yaml),
never the original. Run it yourself on your laptop:
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.evaluate                       # dev split, retrieval only
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.evaluate --set search_method=dense --kinds personal
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.evaluate --answers             # slow, ~20 s per question
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.evaluate --answers --resume 20261124T101500   # after a stop; same settings
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.evaluate --split holdout --confirm-holdout   # once, at the end

Retrieval is scored at note level on the top 50 notes. Unanswerable questions are skipped there.
`needs` column (required, any | all) says what a question needs from its gold notes (answer_note_ids):
    any  one gold note is enough: recall@k is 1 if any gold note is in the top k, else 0
    all  every gold note is needed: recall@k is the fraction of gold notes in the top k
MRR is 1 / rank of the first gold note found (0 if none in the top 50), whatever `needs` says.
Context recall (no model, answerable questions): the top k_final chunks are what generation would send; a question
counts if every phrase of its expected_answer (split on |) appears in them. It tells "the answer never reached the
model" from "the model ignored it", and set k_final=50 gives the most any re-ranking of the candidates could reach.
It is also scored within a token budget (`context_budget` in config.yaml): the top chunks whose text fits in that
many tokens. Use that one to compare chunk sizes, since at equal k_final bigger chunks simply send more text.
It also reports how many questions have all their phrases in the gold notes' own text: when that is below 100%, some
phrases are worded differently from the notes, and no retrieval change can raise context recall past that share.
An `all` question with more than 5 gold notes cannot reach 100% recall@5, so it is left out of the
recall@5 averages and reported at recall@20 and recall@50 instead.

Privacy: prints ids, counts and scores only. last_run.csv (ids and ranks) and answers_last.csv (the
model's replies, with their thinking text when think is on) go to the private data folder; eval/results.csv and
eval/per_question/<run_id>.csv have settings, ids and scores, no text. compare.py pairs the per-question files to test differences.

Speed and tokens are logged too: search_ms (median ms per retrieval search) always; with --answers, per reply the
seconds and Ollama's prompt and reply token counts, and per run answer_s (median seconds per reply), prompt_tokens and
reply_tokens (means), reply_tok_s (generation speed) and llm_params_b. They depend on what else the laptop is doing.
"""
import argparse
import hashlib
import json
import sys
import time

import pandas as pd

from journal_rag.config import (
    apply_overrides,
    chunks_path,
    git_commit,
    keep_awake,
    load_config,
    LOGGED_KEYS,
    model_disk_mb,
    PER_QUESTION_DIR,
    RESULTS_PATH,
)
from journal_rag.core.embed import load_index
from journal_rag.core.generate import (
    answer_question,
    ANSWER_TOKEN_CAP,
    check_local,
    CUT_OFF,
    model_params_b,
    variant_sha,
)
from journal_rag.core.search import rare_terms, search
from journal_rag.evals.prep_questions import KEY_SEP, UNANSWERABLE
from journal_rag.evals.scoring import answer_ok
from journal_rag.evals.textnorm import phrase_in

K_HEADLINE = 5          # the recall cutoff the spec's thresholds use
K_WIDE = (20, 50)       # cutoffs for questions whose gold set cannot fit in the top 5
K_MAX = max(K_WIDE)     # notes scored per question (spec: top 50 candidates)
NEEDS = ("any", "all")
REQUIRED_COLS = ["id", "question", "category", "answer_note_ids", "split", "needs"]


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
        t0 = time.perf_counter()
        hits = search(r.question, cfg, model, chunks, vecs, top_k=K_MAX, kinds=kinds)
        search_ms = 1000 * (time.perf_counter() - t0)
        ranked = [chunks.at[i, "note_id"] for i, _ in hits]
        rows.append(dict(id=r.id, category=r.category, split=r.split, need=r.needs, n_gold=len(gold), search_ms=search_ms,
                         # KB:LIMIT ceiling = best possible recall@5; below 100% means recall@5 is not comparable
                         ceiling_limited=r.needs == "all" and len(gold) > K_HEADLINE,
                         **rank_metrics(r.needs, gold, ranked)))
    return pd.DataFrame(rows)


def phrases_of(r):
    # KB:DECISION (§5.7) without a key_phrases column, expected_answer holds the phrases: split on | and ALL must appear.
    # On 42 hand-reviewed replies the whole cell as one phrase passed 6/22 correct ones, all phrases 14/22, any phrase 18/22 (+2 partial).
    raw = r.key_phrases if hasattr(r, "key_phrases") else r.expected_answer
    return [k for k in raw.split(KEY_SEP) if k.strip()]


def text_tokens(model, chunks):
    """Token count of each chunk's `text` (what generation sends: no title, no special tokens), by chunk row."""
    # KB:LIMIT counted with the embedder's tokenizer, not the LLM's; a proxy, but the same proxy for every chunk size.
    ids = model.tokenizer(chunks["text"].tolist(), add_special_tokens=False)["input_ids"]
    return [len(x) for x in ids]


def within_budget(hits, n_tok, budget):
    """The leading hits whose text fits in `budget` tokens together; always at least one."""
    out, used = [], 0
    for i, _ in hits:
        if out and used + n_tok[i] > budget:
            break
        out.append(i)
        used += n_tok[i]
    return out


def score_context(q, cfg, model, chunks, vecs, kinds):
    """Per answerable question: are the expected phrases in what generation would send? Scored on the top k_final
    chunks (what generate.py sends) and on the top chunks that fit in context_budget tokens."""
    # KB:DECISION the budget score is for comparing chunk sizes: at equal k_final, 400-token chunks send ~2.7x the text of
    # 150-token ones and win context recall by volume alone. At equal tokens the comparison is about where the answer sits.
    n_tok = text_tokens(model, chunks)
    rows = []
    for r in q[q["category"] != UNANSWERABLE].itertuples():
        keys = phrases_of(r)
        # one search serves both cuts: each is a prefix of the same ranked list (top_k only truncates it)
        hits = search(r.question, cfg, model, chunks, vecs, top_k=max(cfg["k_final"], K_MAX), kinds=kinds, collapse=False)
        sent = "\n\n".join(chunks.at[i, "text"] for i, _ in hits[:cfg["k_final"]])
        fit = within_budget(hits, n_tok, cfg["context_budget"])
        sent_b = "\n\n".join(chunks.at[i, "text"] for i in fit)
        found = [phrase_in(k, sent) for k in keys]
        gold = [n for n in r.answer_note_ids.split(";") if n]
        gold_text = "\n\n".join(chunks.loc[chunks["note_id"].isin(gold), "text"])
        nan = float("nan")
        rows.append(dict(id=r.id, category=r.category, ctx_all=float(all(found)) if keys else nan,
                         ctx_cov=sum(found) / len(keys) if keys else nan,
                         ctx_budget=float(all(phrase_in(k, sent_b) for k in keys)) if keys else nan,
                         budget_chunks=len(fit),
                         gold_all=float(all(phrase_in(k, gold_text) for k in keys)) if keys else nan))
    return pd.DataFrame(rows)


def as_float(flags):
    """True / False / None (or the strings evaluate writes) as 1.0 / 0.0 / NaN, so means skip unscored rows."""
    return flags.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)


def run_signature(cfg, args, q_hash):
    """Everything that makes two answer runs comparable; --resume refuses to continue a run where any of it differs."""
    return {**{k: cfg[k] for k in LOGGED_KEYS}, "answer_token_cap": ANSWER_TOKEN_CAP,
            "prompt_sha": variant_sha(cfg),
            "kinds": args.kinds or "all", "split": args.split, "questions_sha": q_hash}


STAT_COLS = ["wall_s", "gen_s", "load_s", "prompt_tokens", "reply_tokens", "tool_calls"]   # per reply (answer_question)
ANSWER_COLS = ["id", "category", "split", "correct", "citations_ok", "truncated", "route", "gold_cut", *STAT_COLS,
               "tools", "answer", "thinking"]   # KB:PRIVACY answer and thinking are text: these files stay in the private data folder


def score_answers(q, cfg, model, chunks, vecs, kinds, partial, run_id):
    """Answer every question, appending each row to `partial` the moment it is done, so a stall or Ctrl-C loses one reply."""
    old = pd.read_csv(partial, dtype=str, keep_default_na=False) if partial.exists() else None
    # KB:GOTCHA rows are appended without a header, so a partial file written before the route column cannot take new rows
    if old is not None and "route" not in old.columns:
        sys.exit(f"{partial.name} predates the route column; it cannot be resumed. Start the run again.")
    # a partial file from before the speed columns gets them blank (replies made then were not timed), so rows still line up
    if old is not None and list(old.columns) != ANSWER_COLS:
        old.reindex(columns=ANSWER_COLS, fill_value="").to_csv(partial, index=False)
    done = old["id"].tolist() if old is not None else []
    if done:
        print(f"  resuming: {len(done)} of {len(q)} already answered")
    for r in q.itertuples():
        if r.id in done:
            continue
        try:
            gold = [n for n in r.answer_note_ids.split(";") if n] if cfg.get("gold_context") else None
            reply, _, _, problems, label, stats = answer_question(r.question, cfg, model, chunks, vecs, kinds=kinds,
                                                                         think=bool(cfg.get("think", False)),
                                                                         gold_ids=gold)
        except (Exception, KeyboardInterrupt) as e:   # a timeout, Ollama down, out of memory, or you pressing Ctrl-C
            sys.exit(f"\nstopped at {r.id} ({len(done)} of {len(q)} saved): {type(e).__name__} {e}\n"
                     f"fix the cause (see README: free memory, is Ollama running?), then continue with:  --answers --resume {run_id}")
        ok = answer_ok(reply, r.category, phrases_of(r))
        cut = any(p.startswith(CUT_OFF) for p in problems)
        verdict = "judge" if ok is None else ("correct" if ok else "WRONG")
        print(f"  {r.id:<8}{verdict:<9}citations {'ok' if not problems else 'FLAGGED'}  {stats['wall_s']:5.1f} s"
              + (f"  routed {label}" if label else "") + ("  (reply cut off at the token cap)" if cut else "")
              + ("  (gold note sent as a window)" if stats["gold_cut"] else ""))
        row = pd.DataFrame([dict(id=r.id, category=r.category, split=r.split, correct=ok,
                                 citations_ok=not problems, truncated=cut, route=label, gold_cut=stats["gold_cut"],
                                 **{c: round(stats[c], 3) for c in STAT_COLS}, tools=stats["tools"], answer=reply,
                                 thinking=stats["thinking"])])[ANSWER_COLS]
        row.to_csv(partial, mode="a", header=not partial.exists(), index=False)
        done.append(r.id)
    ans = pd.read_csv(partial, dtype=str, keep_default_na=False)
    for c in ("citations_ok", "truncated", "gold_cut"):
        ans[c] = ans[c].eq("True")
    ans["correct"] = ans["correct"].map(lambda s: {"True": True, "False": False}.get(s))   # "" (judge-only) -> None
    ans[STAT_COLS] = ans[STAT_COLS].apply(pd.to_numeric, errors="coerce")
    return ans.set_index("id").loc[q["id"]].reset_index()[ANSWER_COLS]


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
    ap.add_argument("--resume", metavar="RUN_ID", help="with --answers: continue a stopped answer run, keeping its saved replies")
    ap.add_argument("--verbose", action="store_true", help="one line per question (ids and scores)")
    args = ap.parse_args()
    if args.resume and not args.answers:
        sys.exit("--resume continues an answer run: add --answers.")
    if args.split != "dev" and not args.confirm_holdout:
        sys.exit("The holdout is run once, at the end. Add --confirm-holdout if this is that run.")

    cfg = load_config()
    apply_overrides(cfg, args.set)
    if args.answers:
        check_local(cfg["llm_model"])   # before anything is saved or loaded
    original = cfg["questions_file"]
    path = original.with_name("questions_clean.csv")   # KB:SPEC (§5.7) prep_questions writes it here
    q = load_questions(path, original)
    q_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:12]   # same hash prep_questions prints
    if args.split != "all":
        q = q[q["split"] == args.split]
    if cfg.get("gold_context"):
        # KB:SPEC gold-context mode (generate.gold_passages): unanswerable questions have no gold notes, so it scores
        # answerable ones only; compare it with a normal run on the same questions, not with that run's overall score.
        if not args.answers:
            sys.exit("gold_context changes only the answers: add --answers.")
        q = q[q["category"] != UNANSWERABLE]
        print("gold-context mode: the gold notes replace retrieval; answerable questions only")
    if q.empty:
        sys.exit(f"no questions in split {args.split!r}")

    print(f"questions : {path.name}  (sha256 {q_hash}), split {args.split}, {len(q)} questions")
    print("config    : " + ", ".join(f"{k}={cfg[k]}" for k in LOGGED_KEYS)
          + f", kinds={'+'.join(args.kinds) if args.kinds else 'all'}")
    model, chunks, vecs = load_index(cfg)
    if args.answers:
        keep_awake()   # an answer run takes tens of minutes; idle sleep would stall it
    # KB:SPEC (§5.8) index size on disk, logged so compare --sizes can show each chunk_tokens x embed_model
    model_mb = model_disk_mb(cfg["embed_model"])
    sizes = dict(n_chunks=len(chunks), embed_dim=vecs.shape[1], vectors_mb=vecs.nbytes / 1e6,
                 chunks_mb=chunks_path(cfg).stat().st_size / 1e6, model_mb=model_mb)
    print(f"index     : {len(chunks)} chunks x {vecs.shape[1]} dims; vectors {sizes['vectors_mb']:.1f} MB, "
          f"chunks file {sizes['chunks_mb']:.1f} MB, model {'?' if model_mb is None else f'{model_mb:.0f}'} MB on disk")

    ret = score_retrieval(q, cfg, model, chunks, vecs, args.kinds)
    ret.to_csv(cfg["data_root"] / "last_run.csv", index=False)
    normal = ~ret["ceiling_limited"]
    capped = ret[ret["ceiling_limited"]]

    print(f"\nRETRIEVAL (note level, top {K_MAX}; unanswerable skipped)")
    print(f"  recall@{K_HEADLINE}  {fmt(ret.loc[normal, f'recall{K_HEADLINE}'].mean())}   over {normal.sum()} questions"
          + (f"   (left out, ceiling below 100%: {', '.join(capped['id'])})" if len(capped) else ""))
    print(f"  MRR       {ret['mrr'].mean():6.3f}   over {len(ret)} questions")
    print(f"  search    {ret['search_ms'].median():6.0f} ms per question (median)")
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
    print(f"  within {cfg['context_budget']} tokens  {fmt(ctx['ctx_budget'].mean())}   "
          f"(mean {ctx['budget_chunks'].mean():.1f} chunks; compare chunk sizes on this)")
    print(f"  all phrases in the gold notes themselves {fmt(ctx['gold_all'].mean())}   (the most context recall can reach)")
    print(f"\n  {'category':<13}{'n':>3}  recall@{K_HEADLINE}     MRR  context")
    for c in r5:
        print(f"  {c:<13}{n_cat[c]:>3}  {fmt(r5[c])}  {mrr[c]:6.3f}  {fmt(ctx_cat.get(c))}")
    # KB:SPEC prep_questions writes `source` (human or llm); older clean files have none. Shown only when both kinds are present.
    if "source" in q.columns and q["source"].nunique() > 1:
        src = q.set_index("id")["source"]
        print(f"\n  {'source':<13}{'n':>3}  recall@{K_HEADLINE}     MRR  context")
        for s in sorted(src.unique()):
            sub = ret[ret["id"].isin(src.index[src == s])]
            print(f"  {s:<13}{len(sub):>3}  {fmt(sub.loc[~sub['ceiling_limited'], f'recall{K_HEADLINE}'].mean())}"
                  f"  {sub['mrr'].mean():6.3f}  {fmt(ctx.loc[ctx['id'].isin(sub['id']), 'ctx_all'].mean())}")
    if args.verbose:
        print("\nPER QUESTION  (id, category, needs, gold notes, ranks of gold notes, recall@5, mrr)")
        for _, r in ret.iterrows():
            print(f"  {r['id']:<8}{r['category']:<13}{r['need']:<5}{r['n_gold']:>3}  {r['gold_ranks']:<22}"
                  f"{r[f'recall{K_HEADLINE}']:5.2f}{r['mrr']:7.3f}")

    now = pd.Timestamp.now()
    # names this run's per-question file; sweeps run one at a time. A resumed run keeps the stopped run's id.
    run_id = args.resume or now.strftime("%Y%m%dT%H%M%S")
    row = dict(timestamp=now.isoformat(timespec="seconds"), run_id=run_id, commit=git_commit(),
               split=args.split, kinds="+".join(args.kinds) if args.kinds else "all",
               **{k: cfg[k] for k in LOGGED_KEYS}, questions_sha=q_hash, n_questions=len(q),
               n_retrieval=len(ret), **{f"recall{K_HEADLINE}": ret.loc[normal, f"recall{K_HEADLINE}"].mean()},
               n_recall5=int(normal.sum()), mrr=ret["mrr"].mean(), n_capped=len(capped), **sizes,
               # KB:DECISION median, not mean: the first search also builds lazy state (e.g. the BM25 index)
               search_ms=ret["search_ms"].median())
    for k in K_WIDE:
        row[f"capped_recall{k}"] = capped[f"recall{k}"].mean() if len(capped) else None
    for c in r5:
        row[f"recall{K_HEADLINE}_{c}"] = r5[c]
        row[f"mrr_{c}"] = mrr[c]
    row.update(context_all=ctx["ctx_all"].mean(), context_cov=ctx["ctx_cov"].mean(), context_gold=ctx["gold_all"].mean(),
               n_context=int(ctx["ctx_all"].notna().sum()), context_budget=cfg["context_budget"],
               context_budget_all=ctx["ctx_budget"].mean(), budget_chunks=ctx["budget_chunks"].mean())

    if args.answers:
        print(f"\nANSWERS ({len(q)} questions, ~20 s each; run {run_id}, saved after every question)")
        (cfg["data_root"] / "answers").mkdir(exist_ok=True)   # kept per run: review_answers pairs verdicts with a run_id
        # KB:PRIVACY the partial file holds reply text, so it stays in the private data folder; it is deleted once the run completes.
        partial = cfg["data_root"] / "answers" / f"{run_id}.partial.csv"
        sig_path = partial.with_suffix(".json")
        sig = run_signature(cfg, args, q_hash)
        if args.resume:
            if not sig_path.exists():
                sys.exit(f"nothing to resume: no saved partial run {run_id}.")
            old = json.loads(sig_path.read_text())
            diff = [k for k in sig if old.get(k) != sig[k]]
            if diff:   # a mixed run would score replies made under different settings as one
                sys.exit(f"cannot resume {run_id}: these settings differ from the stopped run: {', '.join(diff)}")
        else:
            sig_path.write_text(json.dumps(sig))
        ans = score_answers(q, cfg, model, chunks, vecs, args.kinds, partial, run_id)
        ans.to_csv(cfg["data_root"] / "answers_last.csv", index=False)
        ans.to_csv(cfg["data_root"] / "answers" / f"{run_id}.csv", index=False)
        partial.unlink()
        sig_path.unlink()
        scored = ans.assign(correct=as_float(ans["correct"]))   # judge-only questions are NaN and left out of the means
        acc = by_category(scored, "correct")
        n_judge_only = int(scored["correct"].isna().sum())
        # KB:LIMIT (§5.7) upper bound: a hedged reply that contains the key phrases still counts, and any reply
        # containing NOT FOUND passes an unanswerable question. Read answers_last.csv yourself, or run judge.py.
        print(f"\n  answer accuracy (key phrases) {fmt(scored['correct'].mean())} over {len(ans) - n_judge_only}; "
              f"citation check passed {fmt(ans['citations_ok'].mean())}"
              + (f"; {n_judge_only} judge-only question(s) left for judge.py" if n_judge_only else ""))
        if cfg.get("gold_context"):
            row["gold_cut_share"] = ans["gold_cut"].mean()
            print(f"  gold notes sent as a window, not whole: {ans['gold_cut'].sum()} of {len(ans)}")
        if ans["truncated"].any():   # also counted in the citation check; listed because a cut-off reply is not a fair test
            print(f"  cut off at the {ANSWER_TOKEN_CAP}-token cap: {', '.join(ans.loc[ans['truncated'], 'id'])}")
        for c, v in acc.items():
            print(f"  {c:<13}{(ans['category'] == c).sum():>3}  {fmt(v)}")
        row.update(answer_acc=scored["correct"].mean(), citations_ok=ans["citations_ok"].mean(), n_answers=len(ans),
                   **{f"answer_acc_{c}": v for c, v in acc.items()})
        # KB:DECISION answer_s is the median reply time: the first reply also loads the model (and a resumed run's
        # replies span two sittings). reply_tok_s = reply tokens / generation seconds, over the run.
        timed = ans.dropna(subset=["wall_s"])
        if len(timed):
            row.update(answer_s=timed["wall_s"].median(), prompt_tokens=timed["prompt_tokens"].mean(),
                       reply_tokens=timed["reply_tokens"].mean(),
                       reply_tok_s=timed["reply_tokens"].sum() / timed["gen_s"].sum() if timed["gen_s"].sum() else None,
                       llm_params_b=model_params_b(cfg["llm_model"]),
                       tool_share=(timed["tool_calls"] > 0).mean())   # share of replies that called a tool (v7)
            print(f"  speed: {row['answer_s']:.1f} s per reply (median), {row['prompt_tokens']:.0f} prompt and "
                  f"{row['reply_tokens']:.0f} reply tokens (mean), "
                  f"{row['reply_tok_s'] or 0:.1f} reply tokens/s; search {row['search_ms']:.0f} ms (median)")

    # KB:PRIVACY ids and numbers only, so this file is safe to commit. `counted` = in the recall@5 average (see ceiling rule above).
    per_q = ret[["id", "category", f"recall{K_HEADLINE}", "mrr"]].assign(counted=normal)
    per_q = per_q.merge(ctx[["id", "ctx_all", "ctx_cov", "ctx_budget", "budget_chunks", "gold_all"]], on="id", how="left")
    if args.answers:
        # answers also cover unanswerable questions; route is the router's label (ids and labels only), blank if not routed
        # plus each reply's seconds and token counts (numbers only)
        per_q = per_q.merge(ans[["id", "correct", "route", "gold_cut", "wall_s", "prompt_tokens", "reply_tokens",
                                 "tool_calls"]]
                            .rename(columns={"wall_s": "answer_s"}), on="id", how="outer")
    if "source" in q.columns:   # last, so the outer merge's unanswerable rows get it too; compare scripts read columns by name
        per_q["source"] = per_q["id"].map(q.set_index("id")["source"])
    # KB:PRIVACY a count only, never the words: how many rare question words the boost would use (§7 stage 5c)
    qtext = q.set_index("id")["question"]
    per_q["n_rare"] = per_q["id"].map(lambda i: len(rare_terms(qtext[i], chunks, cfg)) if i in qtext.index else 0)
    PER_QUESTION_DIR.mkdir(parents=True, exist_ok=True)
    per_q.to_csv(PER_QUESTION_DIR / f"{run_id}.csv", index=False)
    append_result(row)
    print(f"\nlogged to {RESULTS_PATH}; per-question scores in {PER_QUESTION_DIR / (run_id + '.csv')}; "
          f"ranks in {cfg['data_root'].name}/last_run.csv")


if __name__ == "__main__":
    main()
