"""cite_counts.py - why answers fail the citation check, as counts per router label; one or more answer runs.

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.cite_counts 20261205T144217 20261207T000718

Each reply in <data>/answers/<run>.csv is put in the first of these that fits:
  not_found      NOT FOUND and no citation (the check passes these)
  no_cite        no citation at all
  grouped_only   only grouped citations like [2, 5]; the check read none of them before 2026-12-07 ("no citations")
  no_quote       single citations, none followed by a quote
  some_quoted    some cited passages have a quote right after a citation, some do not
  all_quoted     every cited passage has a quote right after one of its citations
`grouped` counts replies holding any grouped citation; `nf_cited` counts replies that decline (NOT FOUND, or words
such as "the passages don't say") and also cite a passage; the owner found some cite the passage that holds the
answer. `declined` counts every reply that declines in those words, cited or not. `ok` is the run's own citation
check. It needs the passages to test quotes and numbers, and they are not saved, so a reply here can be all_quoted
and still fail (a quote not in the passage, a number past the last passage).

Privacy: reads the private answers files and prints counts only, never reply text.
"""
import argparse
import re

import pandas as pd

from journal_rag.config import load_config
from journal_rag.core.generate import _QUOTES, CITE, numbers

KINDS = ["not_found", "no_cite", "grouped_only", "no_quote", "some_quoted", "all_quoted"]
SINGLE = re.compile(r"\[(\d+)\]")
GROUPED = re.compile(r"\[\d+(?:\s*,\s*\d+)+\]")


def kind(answer):
    a = str(answer).translate(_QUOTES)
    labels = {int(n) for n in SINGLE.findall(a)}
    if not labels:
        if "NOT FOUND" in a.upper() and not GROUPED.search(a):
            return "not_found"
        return "grouped_only" if GROUPED.search(a) else "no_cite"
    quoted = {n for g, _ in CITE.findall(a) for n in numbers(g)} & labels
    if not quoted:
        return "no_quote"
    return "all_quoted" if quoted == labels else "some_quoted"


# KB:GOTCHA (2026-12-07) replies decline in their own words too ("the passages don't say"), not only NOT FOUND.
DECLINE = re.compile(r"NOT FOUND|\b(?:passages?|notes?|text)\b[^.]{0,40}\b(?:do(?:es)?\s*n[o']t|never)\s+"
                     r"(?:say|state|mention|specify|include|contain|indicate)", re.I)


def declines(answer):
    return bool(DECLINE.search(str(answer).translate(_QUOTES)))


def not_found_cited(answer):
    a = str(answer)
    return declines(a) and bool(SINGLE.search(a) or GROUPED.search(a))


def table(answers):
    """Counts per router label (and all): n, ok, grouped and each kind."""
    df = answers.assign(kind=answers["answer"].map(kind),
                        grouped=answers["answer"].astype(str).str.contains(GROUPED),
                        nf_cited=answers["answer"].map(not_found_cited),
                        declined=answers["answer"].map(declines),
                        ok=answers["citations_ok"].astype(str).str.lower().isin(["true", "1", "1.0"]),
                        route=answers.get("route", pd.Series("", index=answers.index)).replace("", "-"))
    rows = []
    for route, g in [*df.groupby("route"), ("all", df)]:
        counts = g["kind"].value_counts()
        rows.append({"route": route, "n": len(g), "ok": int(g["ok"].sum()), "grouped": int(g["grouped"].sum()),
                     "nf_cited": int(g["nf_cited"].sum()), "declined": int(g["declined"].sum()),
                     **{k: int(counts.get(k, 0)) for k in KINDS}})
    return pd.DataFrame(rows).set_index("route")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run ids of answer runs (evaluate --answers)")
    args = ap.parse_args()
    cfg = load_config()
    for run in args.runs:
        path = cfg["data_root"] / "answers" / f"{run}.csv"
        if not path.exists():
            print(f"{run}: no answers file\n")
            continue
        answers = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        print(f"{run}")
        print(table(answers).to_string())   # KB:PRIVACY counts only
        print()


if __name__ == "__main__":
    main()
