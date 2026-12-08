"""compare_runs.py - two judged answer runs side by side, question by question (spec §7 stage 5).

    uv run python -m journal_rag.evals.compare_runs --base 20261127T174048 --new 20261128T120212

compare.py ranks configurations; this reads one change in detail. For the two runs it prints:
  - each run's settings and its judge, phrase-score and citation-check rates (from eval/results.csv);
  - the judge's y difference with a paired-bootstrap 95% interval (same test as compare.py), and how many questions
    are y in both, only one, or neither;
  - per category: y in each run, and the ids gained (y only in the new run) and lost (y only in the base run);
  - per router label, when the new run was routed (prompt versions with routing save `route` per question);
  - replies with every key phrase that the judge did not pass, in each run: a rise means longer replies collect
    phrases without being right (the v2 pattern), and those are the replies to hand-check first.

Reads only eval/results.csv and eval/per_question/<run_id>.csv (ids, categories, scores, labels), so it needs no
private data. Judge verdicts are the gemma4:12b ones judge.py wrote there; hand verdicts are not used here.
"""
import argparse
import sys

import pandas as pd

from journal_rag.config import PER_QUESTION_DIR, RESULTS_PATH
from journal_rag.evals.compare import paired_bootstrap
from journal_rag.evals.prep_questions import UNANSWERABLE

SETTINGS = ["llm_model", "prompt_version", "chunk_tokens", "k_final"]


def load_run(run_id):
    """(per-question frame indexed by id, its results.csv row as a dict). Exits if either is missing or unjudged."""
    path = PER_QUESTION_DIR / f"{run_id}.csv"
    if not path.exists():
        sys.exit(f"no {path}: is {run_id} an answer run made after per-question files existed?")
    pq = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("id")
    if "judge_ok" not in pq.columns or not (pq["judge_ok"] != "").any():
        sys.exit(f"run {run_id} has no judge verdicts: run judge.py --run {run_id} first.")
    # KB:GOTCHA unanswerable questions have no retrieval row, so evaluate leaves their category blank in this file
    pq["category"] = pq["category"].replace("", UNANSWERABLE)
    pq["y"] = pd.to_numeric(pq["judge_ok"], errors="coerce")   # blank = judge error, left out of every count
    res = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False)
    rows = res[res["run_id"] == run_id]
    return pq, (rows.iloc[-1].to_dict() if len(rows) else {})


def rate(row, col):
    try:
        return f"{100 * float(row[col]):.1f}%"
    except (KeyError, ValueError):
        return "-"


def describe(name, run_id, row):
    s = " ".join(str(row.get(k, "") or ("v1" if k == "prompt_version" else "?")) for k in SETTINGS)
    return (f"{name:<5}{run_id}  {s:<32} judge {rate(row, 'judge_acc'):>6}   phrase {rate(row, 'answer_acc'):>6}   "
            f"citations ok {rate(row, 'citations_ok'):>6}")


def ids(frame):
    return ", ".join(frame.index) if len(frame) else "-"


def table(both, by, title):
    """One line per group: n, y in each run, gained and lost ids."""
    print(f"\n{title:<14}{'n':>3}  {'base':>4}  {'new':>4}   gained / lost")
    for g, sub in both.groupby(by, sort=True):
        gained = sub[(sub["y_new"] == 1) & (sub["y_base"] == 0)]
        lost = sub[(sub["y_base"] == 1) & (sub["y_new"] == 0)]
        print(f"{g:<14}{len(sub):>3}  {int(sub['y_base'].sum()):>4}  {int(sub['y_new'].sum()):>4}   "
              f"+ {ids(gained)}   - {ids(lost)}")


def phrase_not_judged(pq):
    """Ids whose reply has every key phrase (phrase score correct) but the judge did not say y."""
    return pq[(pq["correct"] == "True") & (pq["y"] == 0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="run_id of the reference run (e.g. the current best)")
    ap.add_argument("--new", required=True, help="run_id of the run with the change")
    args = ap.parse_args()

    base, base_row = load_run(args.base)
    new, new_row = load_run(args.new)
    if base_row.get("questions_sha") != new_row.get("questions_sha"):
        print(f"WARNING: different question files ({base_row.get('questions_sha')} vs {new_row.get('questions_sha')}); "
              "only questions in both are compared, and edited ones may not be comparable.", file=sys.stderr)
    print(describe("base", args.base, base_row))
    print(describe("new", args.new, new_row))

    both = base[["category", "y"]].join(new[["y"]], how="inner", lsuffix="_base", rsuffix="_new").dropna()
    diff = paired_bootstrap(both["y_new"], both["y_base"])
    yy, yn = int(((both["y_base"] == 1) & (both["y_new"] == 1)).sum()), int(((both["y_base"] == 1) & (both["y_new"] == 0)).sum())
    ny, nn = int(((both["y_base"] == 0) & (both["y_new"] == 1)).sum()), int(((both["y_base"] == 0) & (both["y_new"] == 0)).sum())
    if diff:
        d, lo, hi = diff
        verdict = "tie (interval includes 0)" if lo <= 0 <= hi else ("new better" if lo > 0 else "base better")
        print(f"\nnew - base, judge y: {100 * d:+.1f} points (95% CI {100 * lo:+.1f} to {100 * hi:+.1f}), {len(both)} questions: "
              f"{verdict}")
    print(f"y in both {yy}, base only {yn}, new only {ny}, neither {nn}")

    table(both, "category", "category")
    if "route" in new.columns and (new["route"] != "").any():
        both["route"] = new["route"].reindex(both.index).replace("", "(none)")
        table(both, "route", "routed as")
        crossed = both[(both["route"] == "list") & (both["category"] != "list")]
        if len(crossed):
            print(f"routed list but not list questions: {ids(crossed)} "
                  f"(base y {int(crossed['y_base'].sum())}, new y {int(crossed['y_new'].sum())})")

    pb, pn = phrase_not_judged(base), phrase_not_judged(new)
    print(f"\nevery key phrase present but judged not right: base {len(pb)}, new {len(pn)}"
          + (f"\n  new only: {ids(pn.loc[pn.index.difference(pb.index)])}" if len(pn.index.difference(pb.index)) else ""))


if __name__ == "__main__":
    main()
