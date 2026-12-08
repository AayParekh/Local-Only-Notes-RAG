"""review_answers.py - record your own verdicts on the answers from `evaluate --answers`.

    uv run python -m journal_rag.evals.review_answers init                # make the review sheet for the latest answers run
    uv run python -m journal_rag.evals.review_answers summary             # counts: your verdicts vs the automatic score
    uv run python -m journal_rag.evals.review_answers rescore             # how candidate scoring rules agree with your verdicts
    uv run python -m journal_rag.evals.review_answers init --run 20261017T222108
    uv run python -m journal_rag.evals.review_answers init --carry-from 20261017T222108   # reuse verdicts for unchanged replies

The sheet is <data>/eval/reviews/<run_id>_reviewed.csv, one row per question, with the question, the reference
answer and the model's reply next to each other so you can judge in a spreadsheet. Fill in:
    verdict   y = the reply is right, p = partly right, n = wrong (or NOT FOUND when it could have answered;
              for an unanswerable question, y means it correctly declined)
    failure   when verdict is not y: not_found | wrong | incomplete | wrong_citation | other
    note      anything else (never printed here)
`init` never overwrites your entries: re-running it only adds rows for questions that are missing.
`--carry-from RUN_ID` copies verdict, failure and note from that run's sheet into rows that have no verdict yet,
but only where the reply text is identical, so you only review replies that changed.

The automatic score needs every key phrase to appear, so it marks correct but reworded replies wrong.
`summary` shows how often it disagrees with you, which tells you how much to trust it. If judge.py has graded the
same run, `summary` also compares each judge model with you: a verdict table, how often it passes a reply you
failed (the number that matters most), how often it fails one you passed, and the ids to look at.

    uv run python -m journal_rag.evals.review_answers judge-check --run 20261017T222108   # you vs the judge, row by row

`judge-check` writes <data>/eval/reviews/<run_id>_judge_check.csv: per reply your verdict, the judge's, its reason, the
phrase score, and the current question, expected_answer and key phrases (`changed` says if they were edited since
the run; disagreements first). Fill in, on the rows where agree = no (needed only where one of you said y and the
other did not; a p-vs-n row counts as not right either way):
    who_is_right   me | judge | both (either is fine) | neither | unsure | stale (question changed; leave it out)
    right_verdict  y / p / n, only when neither of you was right, or to override
    note           anything (never printed)
Re-running keeps your entries and prints how the judge alone, the phrase score alone, and triage (review only where
those two disagree) would have scored right / not right against your final verdicts: false passes, false fails, ids.

Privacy: the sheets hold question and reply text, so they stay in the private data folder and these
commands print ids, counts and verdicts only.
"""
import argparse
import re
import sys

import pandas as pd
import snowballstemmer

from journal_rag.config import load_config, RESULTS_PATH
from journal_rag.evals.prep_questions import KEY_SEP
from journal_rag.evals.scoring import answer_ok, split_phrases
from journal_rag.evals.textnorm import phrase_in

_stemmer = snowballstemmer.stemmer("english")
VERDICTS = ("y", "p", "n")
FAILURES = ("not_found", "wrong", "incomplete", "wrong_citation", "other")
FILL = ["verdict", "failure", "note"]


def latest_answers_run():
    r = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False)
    # n_answers, not answer_acc: a run of only judge-only questions has no phrase score
    if "n_answers" not in r.columns or not (r["n_answers"] != "").any():
        sys.exit("no --answers run in eval/results.csv yet.")
    return r[r["n_answers"] != ""].iloc[-1]


def build_sheet(answers, questions):
    """One row per answered question: context columns filled, the verdict columns blank."""
    q = questions.set_index("id")
    sheet = pd.DataFrame({
        "id": answers["id"],
        "category": answers["category"],
        "auto": answers["correct"].map({True: "correct", False: "WRONG"}).fillna("no phrases"),   # judge-only rows
        "said_not_found": answers["answer"].fillna("").str.upper().str.contains("NOT FOUND").map({True: "yes", False: "no"}),
        "citations": answers["citations_ok"].map({True: "ok", False: "FLAGGED"}),
        "question": answers["id"].map(q["question"]),
        "expected": answers["id"].map(q["expected_answer"]) if "expected_answer" in q.columns else "",
        "key_phrases": answers["id"].map(q["key_phrases"]) if "key_phrases" in q.columns else "",
        "answer": answers["answer"],
    })
    for c in FILL:
        sheet[c] = ""
    return sheet


def carry_over(sheet, old):
    """Fill blank verdict/failure/note from an earlier sheet where the reply text is identical. Returns the ids filled."""
    sheet = sheet.reset_index(drop=True)
    m = sheet[["id", "answer"]].merge(old[["id", "answer", *FILL]].rename(columns={"answer": "answer_old"}),
                                      on="id", how="left")
    ok = (sheet["verdict"].str.strip().eq("").to_numpy()
          & m["verdict"].fillna("").str.strip().ne("").to_numpy()
          & m["answer"].fillna("").str.strip().eq(m["answer_old"].fillna("").str.strip()).to_numpy())
    for c in FILL:
        sheet.loc[ok, c] = m.loc[ok, c].to_numpy()
    return sheet, sheet.loc[ok, "id"].tolist()


def merge_new(existing, sheet):
    """Keep every existing row (your entries); append rows for ids the sheet does not have yet."""
    return pd.concat([existing, sheet[~sheet["id"].isin(existing["id"])]], ignore_index=True)


def stems(text):
    return set(_stemmer.stemWords(re.findall(r"[^\W_]+", str(text).casefold())))


def why_too_strict(rows, questions):
    """For replies the scorer failed but you passed: NOT FOUND present, or how the missing key phrases differ."""
    q = questions.set_index("id")
    out = []
    for r in rows.itertuples():
        raw = q.at[r.id, "key_phrases"].split(KEY_SEP) if "key_phrases" in q.columns else [q.at[r.id, "expected_answer"]]
        keys = [k for k in raw if k.strip()]
        missing = [k for k in keys if not phrase_in(k, r.answer)]
        reply = stems(r.answer)
        share = [len(stems(k) & reply) / max(len(stems(k)), 1) for k in missing]
        if not missing:
            why = "all key phrases present"
        elif min(share) == 1:
            why = "missing key phrase: its words are all in the reply (inflection, order or spacing differs)"
        elif max(share) == 0:
            why = "missing key phrase: none of its words are in the reply (paraphrase, number word, other format)"
        else:
            why = "missing key phrase: some of its words are in the reply"
        out.append(f"{why}; {len(keys)} key phrase(s) in the question" + ("; reply also has NOT FOUND" if "NOT FOUND" in r.answer.upper() else ""))
    return pd.Series(out, dtype=str).value_counts()


# Candidate rules for the legacy scorer, each on (expected_answer cell, reply). Phrases in a cell are split on KEY_SEP.
# Every rule also fails a reply that contains NOT FOUND, as the real scorer does.
def _phrases(cell):
    return [k for k in cell.split(KEY_SEP) if k.strip()]


RULES = {
    "whole cell as one phrase (current)": lambda cell, reply: phrase_in(cell, reply),
    "all | phrases present": lambda cell, reply: all(phrase_in(k, reply) for k in _phrases(cell)),
    "any | phrase present": lambda cell, reply: any(phrase_in(k, reply) for k in _phrases(cell)),
    "all | phrases, words stemmed, any order": lambda cell, reply: all(stems(k) <= stems(reply) for k in _phrases(cell)),
}


def rescore(sheet):
    s = sheet.copy()
    s["verdict"] = s["verdict"].str.strip().str.lower()
    done = s[s["verdict"].isin(VERDICTS) & (s["category"] != "unanswerable")]
    counts = done["verdict"].value_counts()
    print(f"{len(done)} reviewed answerable questions: " + ", ".join(f"{v} {counts.get(v, 0)}" for v in VERDICTS))
    print("each cell = replies the rule passes / replies you gave that verdict (a good rule passes most y and few n)\n")
    table = {}
    for name, rule in RULES.items():
        ok = done.apply(lambda r: "NOT FOUND" not in r["answer"].upper() and rule(r["expected"], r["answer"]), axis=1)
        table[name] = {v: f"{int(ok[done['verdict'] == v].sum())} / {counts.get(v, 0)}" for v in VERDICTS}
    print(pd.DataFrame(table).T.to_string())
    multi = done["expected"].str.contains(KEY_SEP, regex=False)
    print(f"\n{int(multi.sum())} of these questions have several | phrases in expected_answer")
    # ids only, so you can open those rows in the sheet
    def passes(rule, r):
        return "NOT FOUND" not in r["answer"].upper() and rule(r["expected"], r["answer"])
    rules = list(RULES.values())
    y = done[done["verdict"] == "y"]
    miss_all = y[~y.apply(lambda r: passes(rules[1], r), axis=1)]["id"].tolist()
    miss_any = y[~y.apply(lambda r: passes(rules[2], r), axis=1)]["id"].tolist()
    print(f"\nreplies you passed (y) that fail 'all | phrases' ({len(miss_all)}): {', '.join(miss_all)}")
    print(f"replies you passed (y) that fail even 'any | phrase' ({len(miss_any)}): {', '.join(miss_any)}")


def summarize(sheet, questions=None, judges=None):
    s = sheet.copy()
    s["verdict"] = s["verdict"].str.strip().str.lower()
    done = s[s["verdict"].isin(VERDICTS)]
    print(f"reviewed {len(done)} of {len(s)} questions")
    odd = s[(s["verdict"] != "") & ~s["verdict"].isin(VERDICTS)]["id"].tolist()
    if odd:
        print(f"verdict must be y, p or n; not counted: {', '.join(odd)}")
    if done.empty:
        return
    by_cat = done.groupby("category")["verdict"].value_counts().unstack(fill_value=0).reindex(columns=list(VERDICTS), fill_value=0)
    by_cat["n_rev"] = by_cat.sum(axis=1)
    by_cat["auto_correct"] = done[done["auto"] == "correct"].groupby("category").size().reindex(by_cat.index, fill_value=0)
    print("\nYOUR VERDICTS BY CATEGORY (y / p / n, and how many the automatic score called correct)")
    print(by_cat[["n_rev", "y", "p", "n", "auto_correct"]].to_string())
    print(f"\n  yours: y {(done['verdict'] == 'y').mean():.0%}, y or p {(done['verdict'] != 'n').mean():.0%}"
          f"   automatic: {(done['auto'] == 'correct').mean():.0%}   (over the {len(done)} reviewed)")
    print("\nAUTOMATIC SCORE vs YOURS (counts)")
    print(pd.crosstab(done["auto"], done["verdict"]).reindex(columns=list(VERDICTS), fill_value=0).to_string())
    print(f"  scorer too strict (it said WRONG, you said y): {int(((done['auto'] == 'WRONG') & (done['verdict'] == 'y')).sum())}")
    print(f"  scorer too lenient (it said correct, you said n): {int(((done['auto'] == 'correct') & (done['verdict'] == 'n')).sum())}")
    strict = done[(done["auto"] == "WRONG") & (done["verdict"] == "y")]
    if questions is not None and len(strict):
        print("\nWHY THE SCORER FAILED THE REPLIES YOU PASSED (counts)")
        print(why_too_strict(strict, questions).to_string())
    bad = done[done["verdict"] != "y"]
    if len(bad):
        print("\nFAILURE TYPES (verdict p or n)")
        print(bad["failure"].str.strip().str.lower().replace("", "(blank)").value_counts().to_string())
    for model, j in (judges or {}).items():
        judge_vs_you(done, j, model)


# KB:DECISION (§7) the judge is trusted for stages 4-5 only if it rarely passes what you failed (judge y, you n) and agrees
# on most clear cases; this prints those counts and the ids to look at.
def judge_vs_you(done, judged, model):
    m = done[["id", "category", "verdict", "failure"]].merge(
        judged[["id", "verdict", "failure"]].rename(columns={"verdict": "judge", "failure": "judge_failure"}), on="id")
    m = m[m["judge"].isin(VERDICTS)]
    if m.empty:
        print(f"\nJUDGE {model}: no verdicts for the questions you reviewed")
        return
    print(f"\nJUDGE {model} vs YOURS ({len(m)} questions both judged; rows = judge, columns = you)")
    print(pd.crosstab(m["judge"], m["verdict"]).reindex(index=list(VERDICTS), columns=list(VERDICTS), fill_value=0).to_string())
    exact = (m["judge"] == m["verdict"]).mean()
    both_y = ((m["judge"] == "y") == (m["verdict"] == "y")).mean()
    print(f"  same verdict {exact:.0%}; same on right (y) vs not {both_y:.0%}"
          f"   judge y {(m['judge'] == 'y').mean():.0%}, yours y {(m['verdict'] == 'y').mean():.0%}")
    lenient = (m["judge"] == "y") & (m["verdict"] == "n")
    strict = (m["judge"] == "n") & (m["verdict"] == "y")
    off_by_one = (m["judge"] != m["verdict"]) & ~lenient & ~strict
    for label, mask in (("too lenient (judge y, you n)", lenient), ("too strict (judge n, you y)", strict),
                        ("one step off (y/p or p/n)", off_by_one)):
        ids = m.loc[mask, "id"].tolist()
        print(f"  {label}: {len(ids)}" + (f"  ({', '.join(ids)})" if ids else ""))
    cats = m.assign(agree=m["judge"] == m["verdict"]).groupby("category")["agree"].agg(["size", "mean"])
    print("  agreement by category: " + ", ".join(f"{c} {r['mean']:.0%} of {int(r['size'])}" for c, r in cats.iterrows()))
    nf = m[(m["verdict"] != "y") & (m["judge"] != "y")]
    if len(nf):
        same_failure = (nf["failure"].str.strip().str.lower() == nf["judge_failure"]).mean()
        print(f"  same failure type where both said p or n: {same_failure:.0%} of {len(nf)}")


# ---- judge-check: you vs the judge, one row per reply, and what each scoring scheme would have got wrong ----------
CHECK_FILL = ["who_is_right", "right_verdict", "note"]
WHO = ("me", "judge", "both", "neither", "unsure", "stale")
PHRASE = {True: "correct", False: "WRONG", None: "no phrases"}


def judge_check_sheet(review, judged, questions):
    """Your verdict, the judge's and the phrase score next to the current question, reference and reply.
    Disagreements first. Old sheets may lack question/expected columns; the current question file fills them."""
    q, j = questions.set_index("id"), judged.set_index("id")
    rows = []
    for r in review.to_dict("records"):
        # KB:DECISION rows you have not reviewed are left out, so a partly reviewed run lists only real disagreements
        if r["id"] not in j.index or r["verdict"].strip().lower() not in VERDICTS:
            continue
        cur = q.loc[r["id"]].to_dict() if r["id"] in q.index else {}
        then_q, then_e = r.get("question", ""), r.get("expected", "")
        now_q, now_e = cur.get("question", ""), cur.get("expected_answer", "")
        keys = split_phrases(cur["key_phrases"]) if "key_phrases" in cur else split_phrases(now_e or then_e)
        mine, theirs = r["verdict"].strip().lower(), j.at[r["id"], "verdict"]
        changed = ("removed from the question file" if not cur else
                   ", ".join(n for n, a, b in (("question", then_q, now_q), ("expected_answer", then_e, now_e))
                             if a.strip() and a.strip() != b.strip()))
        rows.append(dict(id=r["id"], category=r["category"], agree="yes" if mine == theirs else "no", changed=changed,
                         your_verdict=mine, judge_verdict=theirs,
                         phrase_score=PHRASE[answer_ok(r["answer"], r["category"], keys)],
                         question=now_q or then_q, expected_answer=now_e or then_e, key_phrases=cur.get("key_phrases", ""),
                         answer=r["answer"], judge_reason=j.at[r["id"], "reason"],
                         your_failure=r.get("failure", ""), judge_failure=j.at[r["id"], "failure"]))
    if not rows:
        sys.exit("no reviewed replies that the judge also graded: fill in verdicts in the review sheet first.")
    sheet = pd.DataFrame(rows)
    for c in CHECK_FILL:
        sheet[c] = ""
    return sheet.sort_values("agree", kind="stable")   # "no" sorts before "yes"


def keep_entries(sheet, old):
    """Carry your who_is_right / right_verdict / note over from the previous sheet. If the judge's verdict changed
    since (judge.py --redo), `recheck` says so: your entry may no longer apply."""
    old = old.set_index("id")
    sheet["recheck"] = ""
    for i, r in sheet.iterrows():
        if r["id"] in old.index:
            for c in CHECK_FILL:
                sheet.at[i, c] = old.at[r["id"], c]
            if old.at[r["id"], "who_is_right"].strip() and old.at[r["id"], "judge_verdict"] != r["judge_verdict"]:
                sheet.at[i, "recheck"] = f"judge was {old.at[r['id'], 'judge_verdict']} when you filled this"
    return sheet


def who_of(cell):
    """The who_is_right word, read from the start of the cell so a note can follow it ("judge, misses item 2")."""
    m = re.match(r"\s*([A-Za-z]+)", str(cell))
    word = m.group(1).lower() if m else ""
    return word if word in WHO else ""


def truth(r):
    """The verdict to score against: yours where you agree; on a disagreement, right_verdict if given, else the side
    you picked. None where it cannot be told (both, unsure, stale, neither without right_verdict, blank)."""
    if r["agree"] == "yes":
        return r["your_verdict"]
    if r["right_verdict"].strip().lower() in VERDICTS:
        return r["right_verdict"].strip().lower()
    who = who_of(r["who_is_right"])
    if who in ("me", "judge"):
        return {"me": r["your_verdict"], "judge": r["judge_verdict"]}[who]
    # KB:DECISION (§7) the report scores right (y) vs not only, so a p-vs-n disagreement needs no who_is_right: both sides
    # say not right. Left out: stale, and neither without right_verdict (then the truth may be y).
    if who not in ("stale", "neither") and same_side(r):
        return r["your_verdict"]
    return None


def same_side(r):
    """You and the judge differ only below y (p vs n): the same answer on right / not right."""
    return (r["your_verdict"] == "y") == (r["judge_verdict"] == "y")


def judge_check_report(sheet):
    """Counts and ids only. Right = y; the scores the plan ranks by count y only (§7)."""
    s = sheet[sheet["your_verdict"].isin(VERDICTS) & sheet["judge_verdict"].isin(VERDICTS)].copy()
    dis = s[s["agree"] == "no"]
    who = dis["who_is_right"].map(who_of)
    blank = dis["who_is_right"].str.strip() == ""
    unread = ~blank & (who == "")
    below_y = dis.apply(same_side, axis=1) if len(dis) else pd.Series(dtype=bool)
    print(f"{len(s)} replies, {len(dis)} disagreements ({int((~below_y).sum())} on right / not right, "
          f"{int(below_y.sum())} p vs n only); who_is_right read on {who.isin(WHO).sum()}"
          + (f"\n  still blank, right / not right (needed): {', '.join(dis.loc[blank & ~below_y, 'id'])}"
             if (blank & ~below_y).any() else "")
          + (f"\n  blank, p vs n only (scored as not right; optional): {', '.join(dis.loc[blank & below_y, 'id'])}"
             if (blank & below_y).any() else "")
          + (f"\n  not understood (start the cell with {' / '.join(WHO)}): {', '.join(dis.loc[unread, 'id'])}"
             if unread.any() else ""))
    if who.isin(WHO).any():
        print("  " + ", ".join(f"{w} {int((who == w).sum())}" for w in WHO if (who == w).any()))
    if (s["recheck"] != "").any():
        print(f"  judge verdict changed since you filled: {', '.join(s.loc[s['recheck'] != '', 'id'])}")
    s["truth"] = s.apply(truth, axis=1)
    d = s[s["truth"].isin(VERDICTS)]
    left_out = s.loc[~s["truth"].isin(VERDICTS), "id"].tolist()
    print(f"\nRIGHT (y) vs NOT, scored against your final verdicts on {len(d)} replies"
          + (f"; left out (y-line blank, both, unsure, neither without right_verdict, stale): {', '.join(left_out)}"
             if left_out else ""))
    right = d["truth"] == "y"
    judge_y = d["judge_verdict"] == "y"
    has_phrase = d["phrase_score"] != "no phrases"
    phrase_y = d["phrase_score"] == "correct"
    # triage: accept where judge and phrase score agree; review where they disagree, and judge-only rows the judge passes
    review = (has_phrase & (judge_y != phrase_y)) | (~has_phrase & judge_y)
    triage_y = judge_y.where(~review, right)   # reviewed rows get your verdict
    every = pd.Series(True, index=d.index)
    for name, call, scope in (("judge alone", judge_y, every), ("phrase score alone", phrase_y, has_phrase),
                              ("triage", triage_y, every)):
        if not scope.any():
            continue
        c, t, ids = call[scope], right[scope], d.loc[scope, "id"]
        fp, ff = ids[c & ~t].tolist(), ids[~c & t].tolist()
        print(f"  {name:<19} right {(c == t).mean():5.0%} of {int(scope.sum())}   false pass {len(fp)}"
              + (f" ({', '.join(fp)})" if fp else "") + f"   false fail {len(ff)}" + (f" ({', '.join(ff)})" if ff else ""))
    print(f"  triage asks you to review {int(review.sum())} of {len(d)} replies "
          f"(judge and phrase score disagree, or a judge-only question the judge passes)")
    if (~has_phrase).any():
        print(f"  phrase score has no opinion on {int((~has_phrase).sum())} judge-only question(s)")


def load_judges(cfg, run_id):
    """{judge model: its verdicts} for every judge.py file of this run."""
    out = {}
    for p in sorted((cfg["data_root"] / "answers").glob(f"{run_id}.judge.*.csv")):
        j = pd.read_csv(p, dtype=str, keep_default_na=False)
        if len(j):
            out[j["judge_model"].iloc[0]] = j
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["init", "summary", "rescore", "judge-check"])
    ap.add_argument("--run", help="run_id (default: the latest run that has answers)")
    ap.add_argument("--carry-from", metavar="RUN_ID", help="init: reuse verdicts from this run's sheet where the reply is unchanged")
    ap.add_argument("--model", help="judge-check: which judge's verdicts (default: judge_model in config.yaml)")
    args = ap.parse_args()

    cfg = load_config()
    run = latest_answers_run() if not args.run else None
    run_id = args.run or run["run_id"]
    if not run_id:
        sys.exit("that run has no run_id (it predates per-run files); re-run evaluate --answers.")
    path = cfg["data_root"] / "eval" / "reviews" / f"{run_id}_reviewed.csv"

    if args.action == "judge-check":
        if not path.exists():
            sys.exit(f"{path.name} not found: review the run first (init, then fill verdicts).")
        judges = load_judges(cfg, run_id)
        model = args.model or cfg.get("judge_model")
        if model not in judges:
            sys.exit(f"no verdicts from {model} for run {run_id} (found: {', '.join(judges) or 'none'}); run judge.py first.")
        questions = pd.read_csv(cfg["questions_file"].with_name("questions_clean.csv"), dtype=str,
                                keep_default_na=False, encoding="utf-8-sig")
        sheet = judge_check_sheet(pd.read_csv(path, dtype=str, keep_default_na=False), judges[model], questions)
        out = path.with_name(f"{run_id}_judge_check.csv")
        sheet = keep_entries(sheet, pd.read_csv(out, dtype=str, keep_default_na=False)) if out.exists() \
            else sheet.assign(recheck="")
        sheet.to_csv(out, index=False)
        print(f"judge check sheet ({model}): {out}\n")
        return judge_check_report(sheet)

    if args.action in ("summary", "rescore"):
        if not path.exists():
            sys.exit(f"{path.name} not found: run `init` first.")
        if args.action == "rescore":
            return rescore(pd.read_csv(path, dtype=str, keep_default_na=False))
        questions = pd.read_csv(cfg["questions_file"].with_name("questions_clean.csv"), dtype=str,
                                keep_default_na=False, encoding="utf-8-sig")
        return summarize(pd.read_csv(path, dtype=str, keep_default_na=False), questions, load_judges(cfg, run_id))

    per_run = cfg["data_root"] / "answers" / f"{run_id}.csv"
    src = per_run if per_run.exists() else cfg["data_root"] / "answers_last.csv"
    answers = pd.read_csv(src, keep_default_na=False)
    answers["citations_ok"] = answers["citations_ok"].astype(str).eq("True")
    answers["correct"] = answers["correct"].astype(str).map(lambda s: {"True": True, "False": False}.get(s))   # "" -> None
    # KB:GOTCHA answers_last.csv is overwritten by every --answers run; check it is the run being reviewed
    if src.name == "answers_last.csv" and run is not None and len(answers) != int(float(run["n_answers"])):
        sys.exit("answers_last.csv does not match the latest answers run; pass --run for an older one.")
    questions = pd.read_csv(cfg["questions_file"].with_name("questions_clean.csv"), dtype=str, keep_default_na=False,
                            encoding="utf-8-sig")
    sheet = build_sheet(answers, questions)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        new = len(sheet) - int(sheet["id"].isin(existing["id"]).sum())
        sheet = merge_new(existing, sheet)
        if "key_phrases" in questions.columns:   # reference column, not something you edit: refresh it on old sheets too
            sheet["key_phrases"] = sheet["id"].map(questions.set_index("id")["key_phrases"])
        print(f"kept your {len(existing)} existing rows, added {new}")
    if args.carry_from:
        old_path = path.with_name(f"{args.carry_from}_reviewed.csv")
        if not old_path.exists():
            sys.exit(f"{old_path.name} not found next to the new sheet.")
        sheet, carried = carry_over(sheet, pd.read_csv(old_path, dtype=str, keep_default_na=False))
        todo = sheet.loc[sheet["verdict"].str.strip().eq(""), "id"].tolist()
        print(f"carried {len(carried)} verdicts from run {args.carry_from} (reply text identical)")
        print(f"{len(todo)} rows still need your verdict: {', '.join(todo) or 'none'}")
    sheet.to_csv(path, index=False)
    print(f"review sheet for run {run_id}: {path}  ({len(sheet)} questions)")


if __name__ == "__main__":
    main()
