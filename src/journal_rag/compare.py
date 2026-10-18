"""compare.py - one row per configuration from eval/results.csv, best recall@5 first.

    uv run python -m journal_rag.compare                 # dev split
    uv run python -m journal_rag.compare --split holdout

Only runs on the same split and the same (latest) question file are compared, so every row was scored on the
same questions. A configuration is the logged config keys plus `kinds`; its latest run is the one shown.
Only the settings that differ between rows are printed. Percentages are recall@5 (MRR as a plain number).
Columns after `mrr` are recall@5 per category; `cap@20`/`cap@50` are recall for the `all` questions with more
than 5 gold notes, which recall@5 leaves out (see evaluate.py).
`tie_w_best` is yes for every configuration within 10 points of the best recall@5. With about 20 questions
those gaps are noise: keep the simpler option and treat the top row as a candidate, not a finding.

Prints settings and scores only (no note text).
"""
import argparse
import sys

import pandas as pd

from journal_rag.config import LOGGED_KEYS, RESULTS_PATH

TIE_POINTS = 0.10   # spec §6: gaps under about 10 points on ~20 questions are ties
CAT_PREFIX = "recall5_"
METRICS = ["recall5", "mrr", "n_recall5", "capped_recall20", "capped_recall50", "answer_acc", "citations_ok"]


def pct(x):
    return "" if pd.isna(x) else f"{100 * x:.1f}"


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

    # latest question file = the one used by the most recent run; older files' rows are not comparable
    sha = df["questions_sha"].iloc[-1]
    older = int((df["questions_sha"] != sha).sum())
    df = df[df["questions_sha"] == sha]
    config_cols = LOGGED_KEYS + ["kinds"]
    df = df.drop_duplicates(config_cols, keep="last").copy()   # rows are appended in time order

    cats = [c for c in df.columns if c.startswith(CAT_PREFIX) and (df[c] != "").any()]
    num = [c for c in METRICS + cats if c in df.columns]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df = df.sort_values("recall5", ascending=False, kind="stable")
    df["tie_w_best"] = (df["recall5"] >= df["recall5"].max() - TIE_POINTS).map({True: "yes", False: ""})

    varying = [c for c in config_cols if df[c].nunique() > 1]
    out = df[varying].copy()
    out["recall5"] = df["recall5"].map(pct)
    out["mrr"] = df["mrr"].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    out["n"] = df["n_recall5"].map(lambda x: "" if pd.isna(x) else f"{x:.0f}")
    for c in cats:
        out[c[len(CAT_PREFIX):]] = df[c].map(pct)
    for col, name in (("capped_recall20", "cap@20"), ("capped_recall50", "cap@50"),
                      ("answer_acc", "answers"), ("citations_ok", "cites_ok")):
        if col in df.columns and df[col].notna().any():
            out[name] = df[col].map(pct)
    out["tie_w_best"] = df["tie_w_best"]
    out.insert(0, "commit", df["commit"])

    print(f"{len(df)} configuration(s), split {args.split}, question file sha256 {sha}"
          + (f"  ({older} run(s) on older question files left out)" if older else ""))
    fixed = {c: df[c].iloc[0] for c in config_cols if c not in varying}
    print("same in every row: " + ", ".join(f"{k}={v}" for k, v in fixed.items()))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
