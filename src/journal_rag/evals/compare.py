"""compare.py - one row per configuration from eval/results.csv, best recall@5 first.

    uv run python -m journal_rag.evals.compare                    # dev split
    uv run python -m journal_rag.evals.compare --split holdout
    uv run python -m journal_rag.evals.compare --metric context   # rank and test by context recall, within each k_final
    uv run python -m journal_rag.evals.compare --metric budget    # context recall within context_budget tokens (chunk sizes)

Only runs on the same split and the same (latest) question file are compared, so every row was scored on the
same questions. A configuration is the logged config keys plus `kinds`; its latest run is the one shown.
Only the settings that differ between rows are printed. Percentages are recall@5 (MRR as a plain number).
Columns after `mrr` are recall@5 per category; `cap@20`/`cap@50` are recall for the `all` questions with more
than 5 gold notes, which recall@5 leaves out (see evaluate.py).

Ties are tested, not eyeballed. Every configuration was scored on the same questions, so each is compared with
the best one question by question (eval/per_question/<run_id>.csv): `diff` is best minus this configuration in
points of recall@5, and `ci95` is the 95% interval of that difference from a paired bootstrap (questions resampled
with replacement, 10,000 times, fixed seed). `tie_w_best` is yes when the interval includes 0, no when it does not, and
`?` when a run has no per-question file (re-run it). With a dozen configurations, a few "no" rows can be luck, and
the best row is picked from the same data, so treat it as a candidate, not a finding. The test covers which
questions were drawn, not whether they represent your future questions; that is what the holdout is for.

By default the ranking and the bootstrap use recall@5. `--metric context` uses context recall instead (`ctx_all` in
the per-question files: are all expected phrases in the top k_final chunks), for when recall@5 is saturated. Context
recall rises with k_final, so in that mode rows are grouped by k_final and each is tested against the best row with
the same k_final; per-category recall@5 columns are left out. `--metric budget` uses context recall within
`context_budget` tokens (`ctx_budget`), grouped by that budget instead of k_final: the fair way to compare chunk
sizes, because at equal k_final bigger chunks send more text. To ask whether re-ranking helps, use compare_context.py:
it pairs each reranked run with its own no-rerank baseline.

`--metric judge` ranks answer runs by the judge's share of y verdicts (`judge_ok`, written by judge.py) and only
shows runs that were judged; use it for §7 stages 4-5, where llm_model, k_final, chunk_tokens and prompt_version vary.

`--source human` (or `llm`) ranks and tests on one question source only, recomputed from the per-question files;
use it when the top rows tie, since LLM-written questions borrow the notes' wording and are easier to retrieve.

`--sizes` prints a different table: one row per chunk settings x embed_model, with the number of chunks, the size of
the chunks file and of the vectors, and the embedder's files in the Hugging Face cache (all from the latest run with
that index; any split or question file).

Prints settings, scores and sizes only (no note text).
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from journal_rag.config import LOGGED_KEYS, OLD_ROW_DEFAULTS, RESULTS_PATH

CAT_PREFIX = "recall5_"
METRICS = ["recall5", "mrr", "n_recall5", "capped_recall20", "capped_recall50", "context_all", "context_budget_all",
           "budget_chunks", "answer_acc", "citations_ok", "judge_acc", "n_judged"]
# --metric: (results.csv column, per-question column, count column, column whose rows are compared only among themselves)
MODES = {"recall5": ("recall5", "recall5", "n_recall5", None),
         "context": ("context_all", "ctx_all", "n_context", "k_final"),
         "budget": ("context_budget_all", "ctx_budget", "n_context", "context_budget"),
         "judge": ("judge_acc", "judge_ok", "n_judged", None)}
INDEX_KEYS = ["chunk_tokens", "overlap_tokens", "header_on", "embed_model"]
SIZE_COLS = ["n_chunks", "embed_dim", "chunks_mb", "vectors_mb", "model_mb"]


def print_sizes(df):
    """One row per chunk settings x embed_model: chunk count and MB on disk, from the latest run with that index."""
    if "n_chunks" not in df.columns or not (df["n_chunks"] != "").any():
        sys.exit("no run has logged sizes yet: run evaluate or sweep once with this version.")
    s = df[df["n_chunks"] != ""].drop_duplicates(INDEX_KEYS, keep="last").copy()
    s[SIZE_COLS] = s[SIZE_COLS].apply(pd.to_numeric, errors="coerce")
    s["index_mb"] = s["chunks_mb"] + s["vectors_mb"]
    s = s.assign(_t=pd.to_numeric(s["chunk_tokens"], errors="coerce")).sort_values(["embed_model", "_t"])
    out = s[INDEX_KEYS].copy()
    for c in ("n_chunks", "embed_dim"):
        out[c] = s[c].map(lambda x: "" if pd.isna(x) else f"{x:.0f}")
    for c in ("chunks_mb", "vectors_mb", "index_mb", "model_mb"):
        out[c] = s[c].map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
    print("disk per index (MB). index = chunks file + vectors (what one chunk_tokens x embed_model adds to the data "
          "folder);\nmodel = the embedder's files in the Hugging Face cache, shared by every chunk size. "
          "RAM while searching is roughly vectors + model.")
    print(out.to_string(index=False))
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 0
CI = (2.5, 97.5)   # 95% interval


# A fraction as a percentage with one decimal, or "" when missing (an empty cell in the table).
def pct(x):
    return "" if pd.isna(x) else f"{100 * x:.1f}"


def canon(value):
    """One spelling per number, so "1200.0" and "1200" (or "8.0" and "8") count as the same setting."""
    try:
        f = float(value)
    except ValueError:
        return value
    return str(int(f)) if f.is_integer() else str(f)


def load_scores(results_dir, run_id, column="recall5", source=None):
    """Per-question scores of one run (`recall5`, `ctx_all` or `ctx_budget`) as a Series indexed by question id, or None
    if the file or column is missing. recall5 keeps the questions recall@5 counts; the context columns drop those
    without a score (unanswerable, or no expected phrases)."""
    path = results_dir / "per_question" / f"{run_id}.csv"
    if not run_id or not path.exists():
        return None
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    if column not in s.columns:   # files written before the context metric existed have no ctx_all
        return None
    if column == "recall5":
        s = s[s["counted"] == "True"]
    if source:   # human or llm; files from before the source column cannot be split
        if "source" not in s.columns:
            return None
        s = s[s["source"] == source]
    return pd.to_numeric(s.set_index("id")[column], errors="coerce").dropna()


def paired_bootstrap(best, other):
    """(mean difference, low, high) of best - other over the shared questions, or None with under 2 of them."""
    common = best.index.intersection(other.index)
    if len(common) < 2:
        return None
    d = (best[common] - other[common]).to_numpy()
    idx = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(d), (BOOTSTRAP_SAMPLES, len(d)))   # same draws for every pair
    lo, hi = np.percentile(d[idx].mean(axis=1), CI)
    return d.mean(), lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    ap.add_argument("--results", default=str(RESULTS_PATH), help="default: eval/results.csv")
    ap.add_argument("--metric", choices=list(MODES), default="recall5",
                    help="what to rank and test by (default recall5); context is tested within each k_final, "
                         "budget within each context_budget, judge over judged answer runs")
    ap.add_argument("--sizes", action="store_true", help="disk size per chunk settings x embed_model, then exit")
    ap.add_argument("--source", choices=["human", "llm"],
                    help="rank and test on the questions of one source only (from the per-question files)")
    args = ap.parse_args()
    context = args.metric != "recall5"

    try:
        df = pd.read_csv(args.results, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        sys.exit(f"{args.results} not found: run evaluate or sweep first.")
    if args.sizes:
        return print_sizes(df)
    df = df[df["split"] == args.split]
    if df.empty:
        sys.exit(f"no runs on split {args.split!r} in {args.results}")

    # latest question file = the one used by the most recent run; older files' rows are not comparable
    sha = df["questions_sha"].iloc[-1]
    older = int((df["questions_sha"] != sha).sum())
    df = df[df["questions_sha"] == sha]
    config_cols = LOGGED_KEYS + ["kinds"]
    for c in config_cols:   # rows logged before a key was added have no such column, or a blank in it
        if c not in df.columns:
            df[c] = ""
        if c in OLD_ROW_DEFAULTS:
            df.loc[df[c] == "", c] = OLD_ROW_DEFAULTS[c]
    # KB:DECISION one row per configuration: the latest run wins, so re-running a configuration replaces its old row in
    # this table (results.csv keeps both).
    # context_budget is not a logged key (it changes the metric, not retrieval), so only budget mode tells budgets apart
    same_config = config_cols + (["context_budget"] if args.metric == "budget" and "context_budget" in df.columns else [])
    # KB:DECISION the budget score does not depend on k_final, so budget mode treats runs that differ only in k_final as
    # one configuration (otherwise a k_final=50 diagnostic run shows up as a duplicate row).
    if args.metric == "budget":
        same_config = [c for c in same_config if c != "k_final"]
    for c in same_config:   # KB:GOTCHA numbers can be logged as "1200" or "1200.0"; one spelling, or dedupe misses them
        df[c] = df[c].map(canon)
    if args.metric == "judge":   # before the dedupe, so a later retrieval-only run of a configuration cannot hide its judged one
        if "judge_acc" not in df.columns:
            sys.exit("no judged run on this question file: run judge.py on an answers run first.")
        df = df[df["judge_acc"] != ""]
    df = df.drop_duplicates(same_config, keep="last").copy()   # rows are appended in time order

    cats = [] if context else [c for c in df.columns if c.startswith(CAT_PREFIX) and (df[c] != "").any()]   # per-category recall columns that have data
    num = [c for c in METRICS + ["n_context"] + cats if c in df.columns]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    metric_col, per_question_col, n_col, group_col = MODES[args.metric]
    if metric_col not in df.columns:
        sys.exit(f"no {metric_col} column in {args.results}: no run on this question file measured it.")
    # KB:DECISION context recall rises with k_final (budget mode: with the token budget), so each row is tested only
    # against the best row with the same value; otherwise "more text" would be read as "better embedder".
    group = (pd.to_numeric(df[group_col], errors="coerce") if group_col and group_col in df.columns
             else pd.Series(0, index=df.index))
    results_dir = Path(args.results).parent
    run_ids = df["run_id"] if "run_id" in df.columns else pd.Series("", index=df.index)
    scores = {i: load_scores(results_dir, rid, per_question_col, args.source) for i, rid in run_ids.items()}
    if args.source:   # the logged averages cover every question; recompute the ranked metric on this source only
        df[metric_col] = pd.Series({i: (s.mean() if s is not None and len(s) else float("nan")) for i, s in scores.items()})
        df[n_col] = pd.Series({i: (len(s) if s is not None else float("nan")) for i, s in scores.items()})
    # KB:GOTCHA the top row of each group is the reference for the tie test below, so tie_w_best is about the chosen
    # metric only, even though the other metric's column is shown.
    df = (df.assign(_group=group)
            .sort_values(["_group", metric_col], ascending=[True, False], kind="stable", na_position="last"))

    # paired bootstrap of every configuration against the best one in its group
    diff, ci, tie = {}, {}, {}
    for _, g in df.groupby("_group", sort=False, dropna=False):
        best_i = g.index[0]
        for i in g.index:
            if i == best_i:
                tie[i] = "best"
                continue
            res = (paired_bootstrap(scores[best_i], scores[i])
                   if scores[best_i] is not None and scores[i] is not None else None)
            if res is None:
                diff[i] = ci[i] = None
                tie[i] = "?"
            else:
                mean, lo, hi = res
                diff[i], ci[i] = f"{100 * mean:.1f}", f"{100 * lo:.1f} to {100 * hi:.1f}"
                tie[i] = "yes" if lo <= 0 <= hi else "no"

    if args.source:   # every other score column averages all questions; blank them so nothing mixes the two
        for c in METRICS + cats + ["budget_chunks"]:
            if c in df.columns and c != metric_col:
                df[c] = float("nan")
    varying = [c for c in config_cols if df[c].nunique() > 1]   # only settings that differ get a column; the rest print once above the table
    out = df[varying].copy()
    out["recall5"] = df["recall5"].map(pct)
    out["mrr"] = df["mrr"].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    out["n"] = df[n_col].map(lambda x: "" if pd.isna(x) else f"{x:.0f}") if n_col in df.columns else ""
    for c in cats:
        out[c[len(CAT_PREFIX):]] = df[c].map(pct)
    for col, name in (("capped_recall20", "cap@20"), ("capped_recall50", "cap@50"), ("context_all", "context"),
                      ("context_budget_all", "budget"), ("answer_acc", "answers"), ("judge_acc", "judge"),
                      ("citations_ok", "cites_ok")):
        if col in df.columns and df[col].notna().any():
            out[name] = df[col].map(pct)
    if args.metric == "budget" and "budget_chunks" in df.columns:   # what k_final the budget amounted to
        out["b_chunks"] = df["budget_chunks"].map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
        out.insert(0, "tokens", df["context_budget"])
    out["diff"] = pd.Series(diff).reindex(df.index).fillna("")
    out["ci95"] = pd.Series(ci).reindex(df.index).fillna("")
    out["tie_w_best"] = pd.Series(tie)
    out.insert(0, "commit", df["commit"])

    print(f"{len(df)} configuration(s), split {args.split}, question file sha256 {sha}"
          + (f"  ({older} run(s) on older question files left out)" if older else ""))
    if args.source:
        print(f"{args.source}-written questions only: the ranked score and n are recomputed on them; other scores blank")
    print("ranked and tested by " + {
        "recall5": "recall@5; n = questions recall@5 counts",
        "context": "context recall, within each k_final; n = questions with expected phrases",
        "budget": "context recall within the token budget, per budget; n = questions with expected phrases; "
                  "b_chunks = mean chunks that fit",
        "judge": "the judge's y share over all answered questions (unanswerable included); n = questions judged"}[args.metric])
    fixed = {c: df[c].iloc[0] for c in config_cols if c not in varying}
    print("same in every row: " + ", ".join(f"{k}={v}" for k, v in fixed.items()))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
