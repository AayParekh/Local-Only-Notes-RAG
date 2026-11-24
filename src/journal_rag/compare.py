"""compare.py - one row per configuration from eval/results.csv, best recall@5 first.

    uv run python -m journal_rag.compare                    # dev split
    uv run python -m journal_rag.compare --split holdout
    uv run python -m journal_rag.compare --metric context   # rank and test by context recall, within each k_final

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
the same k_final; per-category recall@5 columns are left out. To ask whether re-ranking helps, use compare_context.py:
it pairs each reranked run with its own no-rerank baseline.

Prints settings and scores only (no note text).
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from journal_rag.config import LOGGED_KEYS, OLD_ROW_DEFAULTS, RESULTS_PATH

CAT_PREFIX = "recall5_"
METRICS = ["recall5", "mrr", "n_recall5", "capped_recall20", "capped_recall50", "context_all", "answer_acc", "citations_ok"]
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 0
CI = (2.5, 97.5)   # 95% interval


# A fraction as a percentage with one decimal, or "" when missing (an empty cell in the table).
def pct(x):
    return "" if pd.isna(x) else f"{100 * x:.1f}"


def load_scores(results_dir, run_id, column="recall5"):
    """Per-question scores of one run (`recall5` or `ctx_all`) as a Series indexed by question id, or None if the file
    or column is missing. recall5 keeps the questions recall@5 counts; ctx_all drops those without a score
    (unanswerable, or no expected phrases)."""
    path = results_dir / "per_question" / f"{run_id}.csv"
    if not run_id or not path.exists():
        return None
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    if column not in s.columns:   # files written before the context metric existed have no ctx_all
        return None
    if column == "recall5":
        s = s[s["counted"] == "True"]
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
    ap.add_argument("--metric", choices=["recall5", "context"], default="recall5",
                    help="what to rank and test by (default recall5); context is tested within each k_final")
    args = ap.parse_args()
    context = args.metric == "context"

    try:
        df = pd.read_csv(args.results, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        sys.exit(f"{args.results} not found: run evaluate or sweep first.")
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
    df = df.drop_duplicates(config_cols, keep="last").copy()   # rows are appended in time order

    cats = [] if context else [c for c in df.columns if c.startswith(CAT_PREFIX) and (df[c] != "").any()]   # per-category recall columns that have data
    num = [c for c in METRICS + ["n_context"] + cats if c in df.columns]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    metric_col, per_question_col, n_col = (("context_all", "ctx_all", "n_context") if context
                                           else ("recall5", "recall5", "n_recall5"))
    if metric_col not in df.columns:
        sys.exit(f"no {metric_col} column in {args.results}: no run on this question file measured it.")
    # KB:DECISION context recall rises with k_final, so --metric context tests each row only against the best row with
    # the same k_final; otherwise "more chunks" would be read as "better embedder".
    group = (pd.to_numeric(df["k_final"], errors="coerce") if context and "k_final" in df.columns
             else pd.Series(0, index=df.index))
    # KB:GOTCHA the top row of each group is the reference for the tie test below, so tie_w_best is about the chosen
    # metric only, even though the other metric's column is shown.
    df = (df.assign(_group=group)
            .sort_values(["_group", metric_col], ascending=[True, False], kind="stable", na_position="last"))

    # paired bootstrap of every configuration against the best one in its group
    results_dir = Path(args.results).parent
    run_ids = df["run_id"] if "run_id" in df.columns else pd.Series("", index=df.index)
    scores = {i: load_scores(results_dir, rid, per_question_col) for i, rid in run_ids.items()}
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

    varying = [c for c in config_cols if df[c].nunique() > 1]   # only settings that differ get a column; the rest print once above the table
    out = df[varying].copy()
    out["recall5"] = df["recall5"].map(pct)
    out["mrr"] = df["mrr"].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    out["n"] = df[n_col].map(lambda x: "" if pd.isna(x) else f"{x:.0f}") if n_col in df.columns else ""
    for c in cats:
        out[c[len(CAT_PREFIX):]] = df[c].map(pct)
    for col, name in (("capped_recall20", "cap@20"), ("capped_recall50", "cap@50"), ("context_all", "context"),
                      ("answer_acc", "answers"), ("citations_ok", "cites_ok")):
        if col in df.columns and df[col].notna().any():
            out[name] = df[col].map(pct)
    out["diff"] = pd.Series(diff).reindex(df.index).fillna("")
    out["ci95"] = pd.Series(ci).reindex(df.index).fillna("")
    out["tie_w_best"] = pd.Series(tie)
    out.insert(0, "commit", df["commit"])

    print(f"{len(df)} configuration(s), split {args.split}, question file sha256 {sha}"
          + (f"  ({older} run(s) on older question files left out)" if older else ""))
    print("ranked and tested by " + ("context recall, within each k_final; n = questions with expected phrases"
                                     if context else "recall@5; n = questions recall@5 counts"))
    fixed = {c: df[c].iloc[0] for c in config_cols if c not in varying}
    print("same in every row: " + ", ".join(f"{k}={v}" for k, v in fixed.items()))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
