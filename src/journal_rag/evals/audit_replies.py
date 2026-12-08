"""audit_replies.py - deterministic checks on the replies of a finished answer run, without calling any model (§7 stage 5).

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.audit_replies --run 20261201T185130

Rebuilds the passages each reply was given (same retrieval settings as the run, and the router label the run saved,
so no router call) and checks the saved replies against them:
  1. citations: why the citation check failed, by type (quote not in the cited passage, citation without a quote,
     cites a passage that does not exist, no citations, cut off). The run itself saved only pass / fail.
     The rebuilt check must match the saved one; if it does not, the index changed since the run and the rest is
     not trustworthy (printed as a warning).
  2. list path only (replies routed to list): reply items are the lines that cite a passage.
     - items from other notes: an item whose citations all point to passages from notes other than passage [1]'s.
     - items not in the note: an item whose words match no line of passage [1] (fuzzy: most of its content words).
     - markdown bullets: how many `- item` / `1. item` lines passage [1] has and how many of them the reply mentions.
       A note can hold several lists, so a low share is not always a miss.
     Each is shown with the judge's y / not y on the same replies, to see whether the pattern goes with wrong answers.

Privacy: prints ids, counts and judge verdicts only. Per-question counts go to eval/audit/<run_id>.csv (no text).
"""
import argparse
import re
import sys

import pandas as pd

from journal_rag.config import (
    apply_overrides,
    chunks_path,
    load_config,
    LOGGED_KEYS,
    PER_QUESTION_DIR,
    RESULTS_PATH,
)
from journal_rag.core.embed import load_index
from journal_rag.core.generate import assemble_context, check_citations, CUT_OFF, GROUP
from journal_rag.core.search import search
from journal_rag.evals.compare import canon

AUDIT_DIR = RESULTS_PATH.parent / "audit"
CITED = re.compile(r"\[(\d+)\]")
CITATION = re.compile(r'\[\d+\]\s*("[^"]*")?')
BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?(.+)$")
WORD = re.compile(r"[a-z0-9]+")
MATCH_SHARE = 0.6   # an item matches a line when this share of its content words are in that line
# KB:DECISION citation messages from generate.check_citations, by type; keep in step with its wording
PROBLEM_TYPES = [("quote not in the cited passage", "is not in passage"), ("citation without a quote", "has no quote"),
                 ("cites a passage that does not exist", "passages exist"), ("no citations", "no citations"),
                 ("cut off at the token cap", CUT_OFF)]


def words(text):
    """Content words: lowercase alphanumeric runs of 3+ characters (drops a, of, to, and list markers)."""
    return {w for w in WORD.findall(text.lower()) if len(w) > 2}


def covered(item_words, line_words):
    return bool(item_words) and len(item_words & line_words) / len(item_words) >= MATCH_SHARE


def reply_items(reply):
    """(item text without citations, cited passage numbers) for each reply line that cites a passage."""
    out = []
    for line in reply.splitlines():
        nums = [int(n) for n in CITED.findall(line)]
        if nums:
            out.append((BULLET.sub(r"\1", CITATION.sub(" ", line)).strip(), nums))
    return out


def list_checks(reply, passages, notes):
    """Counts for one reply on the list path (see the module docstring)."""
    items = reply_items(reply)
    note_lines = [words(l) for l in passages[0].splitlines() if words(l)]
    bullets = [words(m[1]) for l in passages[0].splitlines() if (m := BULLET.match(l)) and words(m[1])]
    reply_words = words(CITATION.sub(" ", reply))
    other = sum(1 for _, nums in items if all(1 <= n <= len(notes) and notes[n - 1] != notes[0] for n in nums))
    not_in_note = sum(1 for text, _ in items if not any(covered(words(text), l) for l in note_lines))
    return dict(items=len(items), items_other_notes=other, items_not_in_note=not_in_note,
                note_bullets=len(bullets), bullets_mentioned=sum(covered(b, reply_words) for b in bullets))


def run_settings(cfg, run_id):
    """Apply the run's logged settings (results.csv) to cfg; returns its row. Old rows' blanks keep config.yaml."""
    res = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False)
    rows = res[res["run_id"] == run_id]
    if rows.empty:
        sys.exit(f"run {run_id} has no row in {RESULTS_PATH}.")
    row = rows.iloc[-1]
    # canon: one spelling per number ("150.0" -> "150"), or chunks_path would name a file that does not exist
    apply_overrides(cfg, [f"{k}={canon(row[k])}" for k in LOGGED_KEYS if k in row and row[k] != ""])
    if row.get("prompt_version", "") == "":
        cfg["prompt_version"] = "v1"   # rows from before prompt_version was logged (config.OLD_ROW_DEFAULTS)
    return row


def show(name, ids, judged):
    """A count, its ids, and how many of them the judge passed."""
    y = judged.reindex(ids)
    print(f"  {name}: {len(ids)}" + (f" ({', '.join(ids)}); judge y {int((y == 1).sum())}, not y {int((y == 0).sum())}"
                                     if ids else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run_id of a finished answer run")
    args = ap.parse_args()

    cfg = load_config()
    row = run_settings(cfg, args.run)
    answers_path = cfg["data_root"] / "answers" / f"{args.run}.csv"
    if not answers_path.exists():
        sys.exit(f"no answers file for run {args.run} ({answers_path.name}).")
    ans = pd.read_csv(answers_path, dtype=str, keep_default_na=False)
    if "route" not in ans.columns:
        ans["route"] = ""
    questions = pd.read_csv(cfg["questions_file"].with_name("questions_clean.csv"), dtype=str, keep_default_na=False,
                            encoding="utf-8-sig").set_index("id")
    missing = sorted(set(ans["id"]) - set(questions.index))
    if missing:
        sys.exit(f"questions_clean.csv has no row for: {', '.join(missing)} (question file changed since the run?)")
    if pd.Timestamp(chunks_path(cfg).stat().st_mtime, unit="s") > pd.Timestamp(row["timestamp"]):
        print("WARNING: the chunks file is newer than the run; rebuilt passages may differ from what the model saw.",
              file=sys.stderr)
    pq = PER_QUESTION_DIR / f"{args.run}.csv"
    pq_df = pd.read_csv(pq, dtype=str, keep_default_na=False).set_index("id") if pq.exists() else pd.DataFrame()
    judged = (pd.to_numeric(pq_df["judge_ok"], errors="coerce") if "judge_ok" in pq_df.columns
              else pd.Series(dtype=float))   # no judge pass yet: the judge columns read 0 / 0
    kinds = None if row.get("kinds", "all") in ("", "all") else row["kinds"].split("+")

    model, chunks, vecs = load_index(cfg)
    out, mismatch, regrouped = [], [], []
    for r in ans.itertuples():
        hits = search(questions.at[r.id, "question"], cfg, model, chunks, vecs, top_k=cfg["k_final"], kinds=kinds,
                      collapse=False)
        _, passages, notes = assemble_context(cfg, chunks, hits, r.route)
        problems = check_citations(r.answer, passages)
        saved_ok = r.citations_ok == "True"
        if (not problems) != saved_ok and not (r.truncated == "True" and not saved_ok):
            # KB:GOTCHA a reply with a grouped citation ([2, 5]) was checked by the old rules in runs before 2026-12-07
            # (generate.GROUP), so a difference there is the check, not the passages
            (regrouped if any("," in g for g in GROUP.findall(r.answer)) else mismatch).append(r.id)
        rec = dict(id=r.id, category=r.category, route=r.route, citations_ok=saved_ok, truncated=r.truncated == "True",
                   rechecked_ok=not problems)
        for name, key in PROBLEM_TYPES[:-1]:
            rec[name] = any(key in p for p in problems)
        rec[PROBLEM_TYPES[-1][0]] = rec["truncated"]
        if r.route == "list" and passages:
            rec.update(list_checks(r.answer, passages, notes))
        out.append(rec)
    df = pd.DataFrame(out).set_index("id")

    print(f"run {args.run}: {row.get('llm_model')} prompt {cfg['prompt_version']} {cfg['chunk_tokens']}:{cfg['k_final']}, "
          f"{len(df)} replies; rebuilt citation check matches the saved one on "
          f"{len(df) - len(mismatch) - len(regrouped)} of {len(df)}")
    print(f"  citation check as saved by the run: {int(df['citations_ok'].sum())} of {len(df)} ok; "
          f"with the current check: {int(df['rechecked_ok'].sum())} of {len(df)}"
          + (f" (differs on grouped citations, read since 2026-12-07: {', '.join(regrouped)})" if regrouped else ""))
    if mismatch:
        print(f"  WARNING: differs on {', '.join(mismatch)}: the passages may not be the ones the model saw", file=sys.stderr)

    fail = df[~df["citations_ok"]]
    print(f"\nCITATION CHECK failed on {len(fail)} of {len(df)} replies" + (
        f" (list path {int((fail['route'] == 'list').sum())} of {int((df['route'] == 'list').sum())}, "
        f"others {int((fail['route'] != 'list').sum())} of {int((df['route'] != 'list').sum())})" if (df["route"] != "").any() else ""))
    for name, _ in PROBLEM_TYPES:
        show(name, df.index[df[name]].tolist(), judged)

    lst = df[df["route"] == "list"]
    if len(lst):
        print(f"\nLIST PATH ({len(lst)} replies routed to list)")
        print(f"  items (reply lines with a citation): {int(lst['items'].sum())}, "
              f"{lst['items'].median():.0f} per reply (median)")
        print(f"  items citing only other notes: {int(lst['items_other_notes'].sum())} of {int(lst['items'].sum())}")
        show("replies with any such item", lst.index[lst["items_other_notes"] > 0].tolist(), judged)
        print(f"  items matching no line of passage [1]: {int(lst['items_not_in_note'].sum())} of {int(lst['items'].sum())}")
        show("replies with any such item", lst.index[lst["items_not_in_note"] > 0].tolist(), judged)
        with_b = lst[lst["note_bullets"] > 0]
        print(f"  passage [1] has markdown bullets in {len(with_b)} of {len(lst)}; the reply mentions "
              f"{int(with_b['bullets_mentioned'].sum())} of {int(with_b['note_bullets'].sum())} of those bullets")
        show("replies mentioning under half of the note's bullets",
             with_b.index[with_b["bullets_mentioned"] < with_b["note_bullets"] / 2].tolist(), judged)
        clean = lst.index[(lst["items_other_notes"] == 0) & (lst["items_not_in_note"] == 0)].tolist()
        show("replies with neither (every item cites and matches passage [1])", clean, judged)

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    dest = AUDIT_DIR / f"{args.run}.csv"
    df.reset_index().to_csv(dest, index=False)   # KB:PRIVACY ids, categories, labels and counts only
    print(f"\nper-question counts saved to {dest}")


if __name__ == "__main__":
    main()
