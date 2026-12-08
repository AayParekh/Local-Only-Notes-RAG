"""pass_at_k.py - pass@k and pass^k: how often each question passes across repeated answer runs of one configuration.

    uv run python -m journal_rag.evals.pass_at_k --dry-run     # runs that already count, and how many are still to make
    uv run python -m journal_rag.evals.pass_at_k               # dev: make answer runs until there are 5 judged ones, then report
    uv run python -m journal_rag.evals.pass_at_k --split holdout --confirm-holdout    # the stage-7 holdout, 5 runs
    uv run python -m journal_rag.evals.pass_at_k --runs ID ID ID                      # report on these runs only

A question passes a run when the judge says y (for unanswerable questions: it declined). For j = 1 .. number of runs:
    pass@j   chance that at least one of j runs passes the question, averaged over questions
    pass^j   chance that all j runs pass it, averaged over questions
estimated per question from c passes in n runs (j of the n drawn without replacement). pass@1 = pass^1 is the mean
judge accuracy. The intervals are a 95% bootstrap over questions: they cover which questions were asked, while the
repeats cover run-to-run noise.

Runs that count: same logged settings as config.yaml (plus any --set), same question file, split and judge_model.
Existing ones are reused, so re-running continues where it stopped (a half-done answer run is resumed) and never
repeats a finished run. Missing ones are made one at a time with `evaluate --answers` then `judge`. A run of the dev
split takes ~13 minutes. --runs makes nothing and reads only eval/results.csv and eval/per_question.

Privacy: ids, categories, counts and scores only.
"""
import argparse
import hashlib
from math import comb
import os
import sys

import ollama
import pandas as pd

from journal_rag.config import (
    apply_overrides,
    git_commit,
    keep_awake,
    load_config,
    LOGGED_KEYS,
    OLD_ROW_DEFAULTS,
)
from journal_rag.core.llm import unload_others
from journal_rag.evals.answer_sweep import answered_runs, KINDS, run, stopped_run
from journal_rag.evals.compare import paired_bootstrap
from journal_rag.evals.compare_runs import load_run

K = 5   # KB:DECISION (§7 stage 7) fixed before the holdout, so every repeat belongs to the one look at it
SAME = [*LOGGED_KEYS, "questions_sha", "split", "judge_model"]


def pass_rates(passes, n):
    """passes: Series of y counts per question, each out of n runs. {j: (pass@j per question, pass^j per question)}."""
    return {j: (passes.map(lambda c: 1 - comb(n - int(c), j) / comb(n, j)),
                passes.map(lambda c: comb(int(c), j) / comb(n, j)))
            for j in range(1, n + 1)}


def interval(values):
    """"mean (low to high)" in percent, bootstrapped over questions."""
    out = paired_bootstrap(values, values * 0)
    if out is None:
        return f"{100 * values.mean():5.1f}%"
    mean, lo, hi = out
    return f"{100 * mean:5.1f}%  (95% CI {100 * lo:.1f} to {100 * hi:.1f})"


def report(run_ids):
    loaded = [load_run(r) for r in run_ids]
    rows = [row for _, row in loaded]
    differ = [k for k in SAME if len({str(row.get(k) or OLD_ROW_DEFAULTS.get(k, "")) for row in rows}) > 1]
    if differ:
        sys.exit(f"these runs are not repeats of one configuration; they differ in: {', '.join(differ)}")

    y = pd.concat({r: pq["y"] for r, (pq, _) in zip(run_ids, loaded)}, axis=1)
    missing = y.index[y.isna().any(axis=1)]
    y = y.dropna()
    n = len(run_ids)
    passes = y.sum(axis=1)
    cats = loaded[0][0]["category"].reindex(y.index)

    first = rows[0]
    print(f"\nPASS@K  {first['split']} split, {len(y)} questions x {n} runs, judge {first['judge_model']}")
    print(f"  {first['llm_model']} {first.get('prompt_version') or 'v1'}, think={first.get('think') or 'False'}")
    for r, row in zip(run_ids, rows):
        print(f"  run {r}  commit {row.get('commit', '?'):<14} judge {100 * y[r].mean():5.1f}%")
    if len(missing):
        print(f"  left out, no verdict in some run: {', '.join(missing)}")

    rates = pass_rates(passes, n)
    print(f"\n  {'j':>2}  pass@j  pass^j")
    for j, (at, all_) in rates.items():
        print(f"  {j:>2}  {100 * at.mean():5.1f}%  {100 * all_.mean():5.1f}%")
    print(f"\n  pass@1      {interval(rates[1][0])}")
    if n > 1:
        print(f"  pass@{n:<2}     {interval(rates[n][0])}")
        print(f"  pass^{n:<2}     {interval(rates[n][1])}")

    print(f"\n  {'category':<13}{'n':>3}  pass@1  pass@{n:<2} pass^{n}")
    for c in sorted(cats.unique()):
        ids = cats.index[cats == c]
        print(f"  {c:<13}{len(ids):>3}  {100 * rates[1][0][ids].mean():5.1f}%  {100 * rates[n][0][ids].mean():5.1f}%  "
              f"{100 * rates[n][1][ids].mean():5.1f}%")

    sometimes = passes[(passes > 0) & (passes < n)].sort_values(ascending=False)
    print(f"\n  passed every run {int((passes == n).sum())}, some runs {len(sometimes)}, no run {int((passes == 0).sum())}")
    if len(sometimes):
        print("  unstable (passes of " + str(n) + "): " + ", ".join(f"{i} {int(c)}" for i, c in sometimes.items()))
    print(f"\n  to print this again: uv run python -m journal_rag.evals.pass_at_k --runs {' '.join(run_ids)}")


def judged_and_not(cfg, q_hash, split):
    """(run_ids judged by judge_model, run_ids still to judge) among the answer runs of this configuration."""
    runs = answered_runs(cfg, q_hash, split)
    if not len(runs):
        return [], []
    records = runs.to_dict("records")
    ok = [r["run_id"] for r in records if r.get("judge_acc", "") != "" and r.get("judge_model", "") == cfg["judge_model"]]
    return ok, [r["run_id"] for r in records if r.get("judge_acc", "") == ""]


def make_runs(cfg, q_hash, split, k, overrides):
    """Answer and judge until k runs count. Stops at the first failed step; running again continues from there."""
    keep_awake()
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    client = ollama.Client(timeout=60)
    py = [sys.executable, "-m"]
    while True:
        judged, unjudged = judged_and_not(cfg, q_hash, split)
        if len(judged) >= k:
            return judged
        head = f"\n[{len(judged) + 1}/{k}]"
        if not unjudged:
            partial = stopped_run(cfg, cfg, q_hash, split)
            print(f"{head} " + (f"resuming {partial}" if partial else "answering") + " ...", flush=True)
            unload_others(client, cfg["llm_model"])
            cmd = py + ["journal_rag.evals.evaluate", "--answers", "--split", split]
            if split != "dev":
                cmd.append("--confirm-holdout")
            for pair in overrides:
                cmd += ["--set", pair]
            if not run(cmd + (["--resume", partial] if partial else []), env):
                sys.exit("evaluate failed (see above). Run the same command again to continue.")
            unjudged = judged_and_not(cfg, q_hash, split)[1]
            if not unjudged:
                sys.exit("evaluate ended without a matching row in eval/results.csv.")
        run_id = unjudged[0]
        print(f"{head} judging {run_id} ...", flush=True)
        if not run(py + ["journal_rag.evals.judge", "--run", run_id], env) or run_id not in judged_and_not(cfg, q_hash, split)[0]:
            sys.exit(f"judging {run_id} did not finish (see above). Run the same command again to continue.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "holdout"], default="dev")
    ap.add_argument("--confirm-holdout", action="store_true", help="required for --split holdout")
    ap.add_argument("--k", type=int, default=K, help=f"judged runs wanted (default {K}); more existing ones all count")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config.yaml key for every run (e.g. think=true); repeatable")
    ap.add_argument("--dry-run", action="store_true", help="show what counts and what is missing, run nothing")
    ap.add_argument("--runs", nargs="+", metavar="RUN_ID", help="report on these judged runs only; makes no runs")
    args = ap.parse_args()

    if args.runs:
        if len(set(args.runs)) != len(args.runs):
            sys.exit("--runs lists the same run twice.")
        report(args.runs)
        return
    if args.split == "holdout" and not (args.confirm_holdout or args.dry_run):
        sys.exit("The holdout is run once, at the end. Add --confirm-holdout if this is that run.")
    if args.k < 1:
        sys.exit("--k must be at least 1.")

    cfg = load_config()
    apply_overrides(cfg, args.set)
    clean = cfg["questions_file"].with_name("questions_clean.csv")
    q_hash = hashlib.sha256(clean.read_bytes()).hexdigest()[:12]   # the hash evaluate logs
    # KB:LIMIT matching uses the logged keys, so an edit to code that is not a logged key still counts as a repeat; the
    # report prints each run's commit to check.
    judged, unjudged = judged_and_not(cfg, q_hash, args.split)
    partial = stopped_run(cfg, cfg, q_hash, args.split)
    print(f"{args.split} split, question file {q_hash}, kinds {KINDS}: {len(judged)} judged run(s) of this configuration"
          + (f" ({', '.join(judged)})" if judged else "")
          + (f", {len(unjudged)} not judged" if unjudged else "") + (f", stopped run {partial}" if partial else "")
          + f"; {max(args.k - len(judged), 0)} to go for k={args.k}")
    if args.dry_run:
        return
    if len(judged) < args.k:
        if git_commit().endswith("+dirty"):
            print("WARNING: tracked files differ from the last commit; these rows will log '+dirty'.", file=sys.stderr)
        judged = make_runs(cfg, q_hash, args.split, args.k, args.set)
    report(judged)


if __name__ == "__main__":
    main()
