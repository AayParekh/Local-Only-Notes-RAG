"""note_check.py - would sending the top note whole, for every question, get more answers into what is sent? (§7)

Search only: no answer model is called. Run it yourself, on every answerable question (the holdout is spent, §7):
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.note_check
Prints ids, counts and scores only.

The list path (v3 on) already sends a list-routed question its top chunk's note whole (or the window of it around that
chunk that fits list_note_tokens) as passage [1], then the top k_final chunks not inside it. neighbour_check tested one
chunk either side of each hit, inside today's budget; this tests the whole note, on top of it, for every route:
    today          what the locked prompt version sends, with each question's router label from a v5 answer run
    note 2000      the list path's passages for every question: top note (window up to 2000 tokens) + the rest
    note 4000      the same with a 4000-token window
    2 notes 2000   the top two notes (the top chunk's, then the next note among the top k_final), 2000 tokens each

Read: context recall (every key phrase in what is sent) overall and by split, source, category and route, with the
questions gained and lost against today; tokens sent per question (embedder tokens, as context_budget), median and 90th
percentile, since every extra token is reply time. 'gold' = every phrase is somewhere in the gold notes: the ceiling.
"""
import argparse

import pandas as pd

from journal_rag.config import load_config, PER_QUESTION_DIR
from journal_rag.core.embed import load_index
from journal_rag.core.generate import (
    assemble_context,
    clean_links,
    note_window,
    variant,
)
from journal_rag.core.search import search
from journal_rag.evals.evaluate import load_questions, phrases_of
from journal_rag.evals.prep_questions import UNANSWERABLE
from journal_rag.evals.textnorm import phrase_in

V5_RUNS = ("20261202T213142", "20261204T200813")   # v5 dev and holdout runs: router labels and sources
METHODS = {"note 2000": (1, 2000), "note 4000": (1, 4000), "2 notes 2000": (2, 2000)}


def whole_notes(chunks, hits, n_notes, cap, clean):
    """Passages: the windows of the first n_notes distinct notes among hits (each up to cap tokens), then the hits not
    inside any window. As generate._select_passages's list path when n_notes is 1."""
    tops, seen = [], set()
    for i in hits:
        nid = chunks.at[i, "note_id"]
        if nid not in seen:
            seen.add(nid)
            tops.append(i)
        if len(tops) == n_notes:
            break
    passages, inside = [], set()
    for i in tops:
        text, window = note_window(chunks, i, cap)
        passages.append(text)
        inside.update(window)
    passages += [chunks.at[i, "text"] for i in hits if i not in inside]
    return [clean_links(p) for p in passages] if clean else passages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    ap.add_argument("--routes-from", nargs="+", default=list(V5_RUNS), metavar="RUN_ID",
                    help="answer runs whose router labels and sources split the results (default: the v5 dev and "
                         "holdout runs)")
    args = ap.parse_args()

    cfg = load_config()
    original = cfg["questions_file"]
    q = load_questions(original.with_name("questions_clean.csv"), original)
    q = q[q["category"] != UNANSWERABLE]
    if args.split != "all":
        q = q[q["split"] == args.split]
    q = q[[bool(phrases_of(r)) for r in q.itertuples()]]
    meta = pd.concat([pd.read_csv(PER_QUESTION_DIR / f"{run}.csv", dtype=str, keep_default_na=False)
                      for run in args.routes_from]).drop_duplicates("id").set_index("id")
    model, chunks, vecs = load_index(cfg)
    clean, k = bool(variant(cfg).get("clean_links")), cfg["k_final"]

    def tokens(passages):
        return sum(len(model.tokenizer(p, add_special_tokens=False, verbose=False)["input_ids"]) for p in passages)

    print(f"{len(q)} answerable questions with phrases ({args.split}), k_final {k}, prompt version "
          f"{cfg['prompt_version']}, routes from {', '.join(args.routes_from)}")
    rows = []
    for r in q.itertuples():
        hits = [i for i, _ in search(r.question, cfg, model, chunks, vecs, top_k=k, collapse=False)]
        keys = phrases_of(r)
        m = meta.loc[r.id] if r.id in meta.index else {}
        route = m.get("route", "") or "?"
        gold = [n for n in r.answer_note_ids.split(";") if n]
        gold_text = "\n\n".join(chunks.loc[chunks["note_id"].isin(gold), "text"])
        sent = {"today": assemble_context(cfg, chunks, [(i, 0.0) for i in hits], "list" if route == "list" else "")[1]}
        for name, (n_notes, cap) in METHODS.items():
            sent[name] = whole_notes(chunks, hits, n_notes, cap, clean)
        row = dict(id=r.id, split=r.split, source=m.get("source", "") or "?", category=r.category,
                   route="list" if route == "list" else "not list", gold=all(phrase_in(x, gold_text) for x in keys))
        for name, passages in sent.items():
            row[name] = all(phrase_in(x, "\n\n".join(passages)) for x in keys)
            row[f"{name} tokens"] = tokens(passages)
        rows.append(row)

    df = pd.DataFrame(rows)
    cols = ["today", *METHODS, "gold"]
    groups = [("all", df)]
    for by in ("split", "source", "category", "route"):
        groups += [(f"{v}", d) for v, d in df.groupby(by)] if df[by].nunique() > 1 else []
    print("\ncontext recall: every key phrase in what is sent")
    print(f"{'group':<14}{'n':>4}" + "".join(f"{c:>14}" for c in cols))
    for name, d in groups:
        print(f"{name:<14}{len(d):>4}" + "".join(f"{d[c].mean():>14.1%}" for c in cols))
    print("\nagainst today: gained / lost")
    for name in METHODS:
        gained = ", ".join(df.loc[df[name] & ~df["today"], "id"]) or "-"
        lost = ", ".join(df.loc[~df[name] & df["today"], "id"]) or "-"
        print(f"  {name:<14}+ {gained}   - {lost}")
    print("\ntokens sent per question (embedder tokens): median / 90th percentile; not list = not routed to list")
    nl = df["route"] == "not list"
    for name in ["today", *METHODS]:
        t = df[f"{name} tokens"]
        print(f"  {name:<14}all {t.median():>6.0f} / {t.quantile(0.9):>6.0f}    "
              f"not list {t[nl].median():>6.0f} / {t[nl].quantile(0.9):>6.0f}")
    print(f"  {(~df['gold']).sum()} questions cannot pass any method: a phrase is not in their gold notes "
          f"({', '.join(df.loc[~df['gold'], 'id'])})")


if __name__ == "__main__":
    main()
