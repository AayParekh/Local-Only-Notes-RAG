"""compare_context.py - does re-ranking help context recall? Each reranked run against its matching baseline.

    uv run python -m journal_rag.compare_context                 # dev split
    uv run python -m journal_rag.compare_context --split holdout

compare.py tests differences in recall@5 against the best row. This tests the context metric (`ctx_all` in
eval/per_question/<run_id>.csv: are all expected phrases in the top k_final chunks) and pairs every run with
rerank_on=true with the run that has rerank_on=false and every other logged setting equal, so the only thing that
changed is the re-ranker (and `k_candidates`, which a baseline without re-ranking barely uses).

For each pair, questions are matched by id. `diff` is reranked minus baseline in points of context recall, and
`ci95` is its 95% paired-bootstrap interval (same routine as compare.py). `gained` / `lost` are the questions that
flipped from missing to complete or back; their ids are listed below the table. A verdict of `tie` means the
interval includes 0: with a few dozen questions that is the usual outcome for a difference of one to three questions,
so it says "cannot tell", not "no effect".

For ranking configurations by recall@5 (embedders, search methods, chunk sizes), use compare.py instead.

Prints settings, scores and question ids only (no note text).
"""
import argparse
from pathlib import Path
import sys

import pandas as pd

from journal_rag.compare import paired_bootstrap
from journal_rag.config import LOGGED_KEYS, OLD_ROW_DEFAULTS, RESULTS_PATH

# A configuration is the logged keys plus `kinds`, as in compare.py.
CONFIG_COLS = LOGGED_KEYS + ["kinds"]
# KB:DECISION a reranked run and its baseline must agree on every setting except rerank_on and k_candidates. Without a
# reranker k_candidates only sets how long the dense list is (k_final is at most as big), so one baseline serves every pool size.
PAIR_KEYS =[c for c in CONFIG_COLS if c not in ("rerank_on", "k_candidates")]


def load_ctx(results_dir, run_id):
    """Per-question ctx_all of one run as a Series indexed by question id, or None if the file is missing.
    ctx_all is 1 if every expected phrase is in the top k_final chunks, else 0; unanswerable questions and questions
    without phrases have none and are dropped."""
    path = results_dir / "per_question" / f"{run_id}.csv"
    if not run_id or not path.exists():
        return None
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    return pd.to_numeric(s.set_index("id")["ctx_all"], errors="coerce").dropna()


def pick_baseline(row, base):
    """The rerank_on=false row with the same pair keys, preferring the same k_candidates, else the largest."""
    same = base[(base[PAIR_KEYS] == row[PAIR_KEYS]).all(axis=1)]
    if same.empty:
        return None
    exact = same[same["k_candidates"] == row["k_candidates"]]
    return exact.iloc[-1] if not exact.empty else same.loc[pd.to_numeric(same["k_candidates"]).idxmax()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    ap.add_argument("--results", default=str(RESULTS_PATH), help="default: eval/results.csv")
    args = ap.parse_args()

    try:
        df = pd.read_csv(args.results, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        sys.exit(f"{args.results} not found: run evaluate or sweep first.")
    df = df[df["split"] == args.split]
    if df.empty:
        sys.exit(f"no runs on split {args.split!r} in {args.results}")

    sha = df["questions_sha"].iloc[-1]   # older question files are not comparable, as in compare.py
    df = df[df["questions_sha"] == sha]
    for c in CONFIG_COLS:
        if c not in df.columns:
            df[c] = ""
        if c in OLD_ROW_DEFAULTS:
            df.loc[df[c] == "", c] = OLD_ROW_DEFAULTS[c]
    df = df.drop_duplicates(CONFIG_COLS, keep="last")

    results_dir = Path(args.results).parent
    base = df[df["rerank_on"] == "False"]
    rows, flips = [], []
    for _, r in df[df["rerank_on"] == "True"].iterrows():
        b = pick_baseline(r, base)
        if b is None:
            print(f"no rerank_on=false baseline for k_candidates={r['k_candidates']}, k_final={r['k_final']}: run one.")
            continue
        sr, sb = load_ctx(results_dir, r["run_id"]), load_ctx(results_dir, b["run_id"])
        if sr is None or sb is None:
            print(f"missing per-question file for k_candidates={r['k_candidates']}, k_final={r['k_final']}: re-run it.")
            continue
        common = sr.index.intersection(sb.index)   # only questions both runs scored are compared
        res = paired_bootstrap(sr[common], sb[common])   # reranked minus baseline: positive means the reranker helped
        if res is None:
            continue
        mean, lo, hi = res
        # gained = missing in the baseline, complete when reranked; lost = the reverse
        gained = sorted(common[(sr[common] > sb[common]).to_numpy()])
        lost = sorted(common[(sr[common] < sb[common]).to_numpy()])
        rows.append(dict(k_candidates=r["k_candidates"], k_final=r["k_final"], base_k_cand=b["k_candidates"],
                         n=len(common), base=f"{100 * sb[common].mean():.1f}", reranked=f"{100 * sr[common].mean():.1f}",
                         diff=f"{100 * mean:+.1f}", ci95=f"{100 * lo:.1f} to {100 * hi:.1f}",
                         gained=len(gained), lost=len(lost),
                         # KB:LIMIT "tie" = the interval includes 0, so a bound of exactly 0.0 counts as a tie; with ~42 questions
                         # that means "cannot tell", not "no effect".
                         verdict="tie" if lo <= 0 <= hi else ("reranker better" if mean > 0 else "reranker worse")))
        flips.append((r["k_candidates"], r["k_final"], gained, lost))

    if not rows:
        sys.exit("no reranked runs with a matching baseline on this split and question file.")
    out = pd.DataFrame(rows)
    out = out.assign(_k=pd.to_numeric(out["k_final"]), _c=pd.to_numeric(out["k_candidates"]))
    out = out.sort_values(["_k", "_c"]).drop(columns=["_k", "_c"])
    print(f"context recall (all expected phrases in the top k_final chunks), split {args.split}, question file sha256 {sha}")
    print("same in every row: " + ", ".join(f"{c}={df[c].iloc[0]}" for c in PAIR_KEYS if c != "k_final" and df[c].nunique() == 1))
    print(out.to_string(index=False))
    print("\nquestions that flipped (reranked vs its baseline):")
    for kc, kf, gained, lost in sorted(flips, key=lambda f: (int(f[1]), int(f[0]))):
        print(f"  k_candidates={kc}, k_final={kf}: gained {', '.join(gained) or '-'}; lost {', '.join(lost) or '-'}")


if __name__ == "__main__":
    main()
