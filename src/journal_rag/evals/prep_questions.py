"""prep_questions.py - clean, validate and split eval/questions.csv; write questions_clean.csv.

Replaces check_questions.py and assign_splits.py. In order it:
  1. cleans the file (whitespace, case, note-id repair, key-phrase dedupe), counting every fix;
  2. validates it against the notes archive (ids, key phrases, categories, bias checks);
  3. assigns dev/holdout splits to rows that have none (pinned rows are left alone);
  4. writes questions_clean.csv next to the input. The input file is never modified.

Privacy: prints IDs, counts and scores only. It never prints question text,
expected answers, key phrases or note text, so the output is safe to paste or share.

Run it yourself on your laptop:
    uv run python -m journal_rag.evals.prep_questions              # paths come from config.yaml
    uv run python -m journal_rag.evals.prep_questions --verbose    # adds one line per question
Exit code: 1 if there is any hard error, else 0. With hard errors nothing is written
unless --allow-errors is given.

key_phrases (optional column)
    Short phrases that must ALL appear in a model's reply for it to count as correct.
    Separate phrases with | (not ;, because "Steins;Gate" and note ids contain ;).
    Matching rule - evaluate.py must import textnorm.norm and apply it to BOTH the reply
    and each phrase, then test `phrase in reply`: lowercase, curly quotes -> straight,
    punctuation and spaces removed.
    If the column exists, expected_answer becomes a free-form reference answer for you and
    judge.py to read (its length is no longer checked). Answerable rows need key_phrases, an
    expected_answer, or both: a row with only expected_answer is "judge-only" (for answers the
    notes do not state word for word); context recall and the phrase score skip it.
    Unanswerable rows leave answer_note_ids, expected_answer and key_phrases all empty.
    If the column is missing, expected_answer holds the phrases instead: split on | and
    ALL must appear (evaluate.py, textnorm.phrase_in: whole-word for digits-only items and
    items of 2 characters or fewer, word-start otherwise).
    In both modes every phrase is checked against the answer note text: a phrase in no note is a
    hard error; one only in other notes, or one the scorer's word rule rejects, is a warning.

source (optional column)
    Who wrote the question: human or llm. evaluate.py copies it into eval/per_question/<run_id>.csv and
    prints scores per source, so you can see whether model-written questions are easier than yours.
    No column: every row is marked human in questions_clean.csv (the file predates LLM suggestions).
    Column present: a blank or other value is a hard error, so provenance is never guessed.

The COVERAGE GAPS section of the report shows how many questions each category still needs to reach --target-dev
answerable dev questions, and which notes no question uses as an answer (counts only, no text).
"""
import argparse
from collections import Counter, defaultdict
from difflib import get_close_matches
import hashlib
import math
from pathlib import Path
import re
import statistics
import sys
import unicodedata

import numpy as np
import pandas as pd

from journal_rag.config import chunks_path, load_config
from journal_rag.evals.textnorm import content_words, norm, phrase_in, title_overlap

# ---- Settings (rules of thumb from the spec, not standards) -----------------
# KB:DECISION categories are read from the spreadsheet, not hard-coded, so adding one (e.g. "multi-note") needs no code
# change. Only "unanswerable" is reserved: it has no answer notes/keys and gets its own checks.
UNANSWERABLE = "unanswerable"
CATEGORY_RANGE = (4, 6)    # spec: 4-6 categories; outside this is a warning
TYPO_CUTOFF = 0.8          # two category labels this similar are probably one label typed twice
MIN_PER_CATEGORY = 10      # below this, a per-category score is mostly noise
ECHO_THRESHOLD = 0.5      # title_overlap at/above this = question "echoes" the title
MAX_ECHO_SHARE = 0.5      # spec: at least half the questions paraphrased away
MAX_ANSWER_CHARS = 80     # legacy mode: longer expected answers rarely substring-match
SHORT_ANSWER_CHARS = 3    # legacy mode: "No", "Yes", "20" also match inside other words/numbers
LONG_NOTE_WORDS = 2000    # the spec's "long note" cutoff
MIN_QUESTIONS = 60        # spec: at least 60 questions
MIN_UNANSWERABLE = 0.10   # spec: at least 10% unanswerable
VALID_SPLITS = {"", "dev", "holdout"}   # blank until this script assigns them
HOLDOUT_SHARE = 1 / 3     # spec: about 1/3 of each category goes to holdout
SPLIT_SEED = 42
MIN_PER_SPLIT = 2         # fewer dev or holdout rows than this in a category = noise

KEY_SEP = "|"             # separator inside the key_phrases cell
MAX_KEYS = 5              # all keys must appear, so more keys = more ways to fail
MAX_KEY_CHARS = 40        # long phrases are easy for a model to reword
MIN_KEY_CHARS = 4         # shorter (normalized) phrases match inside other words ("no" in "know")
COMMON_KEY_NOTES = 5      # a phrase found in more notes than this proves little
NEAR_DUP_JACCARD = 0.8    # topic-word overlap at/above this = near-duplicate questions
OVERUSED_NOTE = 3         # an answer note used by this many questions is over-represented
MIN_FILENAME_CHARS = 6    # shorter filenames would match too many questions

# KB:SPEC who wrote a question. Any other value is a hard error.
# KB:DECISION a missing `source` column means every row was written by hand and is filled with "human" in questions_clean.csv
# only (the original is never modified); once the column exists a blank cell is an error instead of a guess.
VALID_SOURCES = ("human", "llm")
DEFAULT_SOURCE = "human"
# KB:DECISION 100 answerable dev questions, so one question moves a per-question score (recall@5, context recall) by
# about 1 point; split evenly over the categories, each category score then moves 5 points per question.
TARGET_DEV = 100
LENGTH_BUCKETS = (100, 300, 1000, LONG_NOTE_WORDS)   # word-count edges for the notes table in COVERAGE GAPS

TEXT_COLS = ["question", "expected_answer"]
SHOWN_IDS = 8             # row ids listed per cleaning action


# ---- Small helpers ------------------------------------------------------------
def show(items):
    """Print (id, message) pairs, one per line."""
    for rid, msg in items:
        print(f"  {rid:<8} {msg}")


def tidy(text):
    """NFKC, whitespace runs -> one space, trimmed."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def id_variants(note_id, prefix):
    """Normalized spellings a person might use for a note id: with/without the
    leading folder (raw/) and the .md extension."""
    bare = note_id[len(prefix):] if note_id.lower().startswith(prefix.lower()) else note_id
    bases = {note_id, bare}
    bases |= {b[:-3] for b in bases if b.lower().endswith(".md")}
    return {norm(b) for b in bases}


def build_resolver(note_ids, prefix):
    """Return resolve(text) -> (canonical id | None, n_matches)."""
    lookup = defaultdict(set)
    for n in note_ids:
        for v in id_variants(n, prefix):
            lookup[v].add(n)
    exact = set(note_ids)

    def resolve(text):
        if text in exact:
            return text, 1
        hits = set()
        for v in id_variants(text.replace("\\", "/"), prefix):
            hits |= lookup.get(v, set())
        return (next(iter(hits)), 1) if len(hits) == 1 else (None, len(hits))

    return resolve


# KB:DECISION expected phrases are checked against the answer notes in both modes (key_phrases, and legacy expected_answer
# split on |): one missing phrase sets evaluate's gold_all to 0. Not found in any note = hard error; only in other notes,
# or only under norm (the scorer's phrase_in word rule rejects it) = warning. Reported by position, never the text.
def check_phrase(rid, label, phrase, valid, norm_text, raw_text, errors, warnings):
    """Is one expected phrase in the answer note(s) under the scorer's rule? `label` names it in the report ("key 2")."""
    nk = norm(phrase)
    hits = [n for n, t in norm_text.items() if nk in t]
    if not any(n in valid for n in hits):
        if hits:
            warnings.append((rid, f"{label} is in {len(hits)} other note(s) but not the answer note(s): "
                                  "wrong note id, or reworded?"))
        else:
            errors.append((rid, f"{label} not found in any note (typo? written from memory?)"))
    elif not any(phrase_in(phrase, raw_text[n]) for n in valid):
        warnings.append((rid, f"{label} is in the answer note only with spaces/punctuation ignored; the scorer "
                              "rejects it (starts mid-word, or a short item that is not a whole word)"))
    elif len(hits) > COMMON_KEY_NOTES:
        warnings.append((rid, f"{label} appears in {len(hits)} notes: it barely proves the right note was used"))


# ---- Step 1: clean ---------------------------------------------------------------
def clean(q, resolve, note_ids, has_keys, errors):
    """Return (cleaned frame, actions). actions maps a fix name to the row ids it touched.
    Unresolvable note ids stay in the cell as written and are reported as hard errors."""
    actions = defaultdict(list)

    def rid_of(i):
        return q.at[i, "id"] or f"row{i + 2}"   # row N = line N of the csv file

    def fix(i, what):
        actions[what].append(rid_of(i))

    raw = q.copy()
    q = q.apply(lambda col: col.str.strip())  # strip stray spaces on every cell
    for col in q.columns:
        for i in q.index[raw[col] != q[col]]:
            fix(i, "whitespace stripped from a cell")

    # id filled (or not), rest empty; `source` is ignored so a column pre-filled down the sheet keeps blank rows blank
    placeholder = (q.drop(columns=["id", "source"], errors="ignore") == "").all(axis=1)
    n_dropped = int(placeholder.sum())
    q = q[~placeholder].copy()

    for i in q.index:
        for col in TEXT_COLS:
            new = tidy(q.at[i, col])
            if new != q.at[i, col]:
                q.at[i, col] = new
                fix(i, "text normalized (NFKC / inner whitespace)")
        for col in ("category", "split", "source"):
            if col in q.columns and q.at[i, col] != q.at[i, col].lower():
                q.at[i, col] = q.at[i, col].lower()
                fix(i, f"{col} lowercased")

        # answer_note_ids: split, repair, dedupe in order
        pieces = [p.strip() for p in re.split(r"[;\n]", q.at[i, "answer_note_ids"]) if p.strip()]
        out, bad = [], []
        for p in pieces:
            canon, n_hit = resolve(p)
            if canon is None and "," in p:  # "a.md, b.md" typed with a comma
                parts = [x.strip() for x in p.split(",") if x.strip()]
                got = [resolve(x)[0] for x in parts]
                if parts and all(got):
                    out.extend(got)
                    fix(i, "note ids repaired")
                    continue
            if canon is None:
                bad.append(p)
                near = get_close_matches(p, note_ids, n=1, cutoff=0.6)
                hint = f" (closest id: {near[0]})" if near else ""
                what = "note id ambiguous" if n_hit > 1 else "note id not found"
                errors.append((rid_of(i), f"{what}: {p}{hint}"))
                out.append(p)
                continue
            if canon != p:
                fix(i, "note ids repaired")
            out.append(canon)
        deduped = list(dict.fromkeys(out))
        if len(deduped) < len(out):
            fix(i, "duplicate note ids removed")
        q.at[i, "answer_note_ids"] = ";".join(deduped)

        # key_phrases: split, tidy, drop empties, dedupe by normalized form
        if has_keys:
            phrases = [tidy(k) for k in q.at[i, "key_phrases"].split(KEY_SEP)]
            seen, kept = set(), []
            for k in phrases:
                if k and norm(k) not in seen:
                    seen.add(norm(k))
                    kept.append(k)
            new = KEY_SEP.join(kept)
            if new != q.at[i, "key_phrases"]:
                fix(i, "key phrases tidied (spacing / empties / duplicates)")
            q.at[i, "key_phrases"] = new

    if n_dropped:
        actions["empty placeholder rows dropped"] = [f"{n_dropped} row(s)"]
    return q, actions


# ---- Step 3: splits ----------------------------------------------------------------
# KB:SPEC (§5.7) assigns dev/holdout at random within each category (about 1/3 holdout) and never overwrites a split.
# KB:DECISION rows with a non-empty split are treated as pinned (tuned questions go to dev by hand first) and are left alone;
# only rows with an empty split are assigned. Rows are visited in id order so the result does not depend on row order.
def holdout_count(n):
    """How many of n unsplit questions in one category go to the holdout (at least 1, never all of them)."""
    n_hold = max(1, round(n * HOLDOUT_SHARE))
    return min(n_hold, n - 1) if n > 1 else 0


def assign_splits(q, valid_idx):
    todo = [i for i in valid_idx if q.at[i, "split"] == ""]
    rng = np.random.default_rng(SPLIT_SEED)
    by_cat = defaultdict(list)
    for i in sorted(todo, key=lambda i: q.at[i, "id"]):
        by_cat[q.at[i, "category"]].append(i)
    for cat in sorted(by_cat):
        g = by_cat[cat]
        hold = set(rng.choice(len(g), holdout_count(len(g)), replace=False).tolist())
        for k, i in enumerate(g):
            q.at[i, "split"] = "holdout" if k in hold else "dev"
    return len(todo)


# ---- Coverage gaps ------------------------------------------------------------------
def new_rows_for_dev(need):
    """Fewest new questions in one category that leave `need` of them in dev after the usual split."""
    n = need
    while n - holdout_count(n) < need:
        n += 1
    return n


def dev_shortfall(dev, cats, target_dev):
    """(per-category target, {category: (short, new rows)}): dev questions missing against the target, and the new
    questions to write to close it when new rows get the usual random split. `dev` counts dev questions per category."""
    per_cat = math.ceil(target_dev / len(cats))
    short = {c: max(0, per_cat - dev[c]) for c in cats}
    return per_cat, {c: (short[c], new_rows_for_dev(short[c])) for c in cats}


def unanswerable_needed(n_answerable):
    """Unanswerable questions the spec's minimum share asks for, given this many answerable ones."""
    return math.ceil(n_answerable * MIN_UNANSWERABLE / (1 - MIN_UNANSWERABLE))


# KB:LIMIT most notes will never be an answer note (a few hundred questions cannot cover hundreds of notes), so "unused"
# is where to aim new questions, not a defect; short and trivial notes are poor targets.
def report_gaps(rows, categories, notes, target_dev):
    """Print where the question set is thin: the shortfall per category against the dev target, and which notes no
    question uses as an answer, by kind and length. Counts only, never question or note text."""
    cats = [c for c in categories if c != UNANSWERABLE]
    if not cats:
        return
    dev = Counter(r["category"] for r in rows if r["split"] == "dev")
    per_cat, need = dev_shortfall(dev, cats, target_dev)
    print(f"\nCOVERAGE GAPS  (target: {per_cat * len(cats)} answerable dev questions, {per_cat} per category)")
    print(f"  {'category':<13}{'dev':>4}{'target':>8}{'short':>7}{'new rows':>10}")
    short_total = new_total = 0
    for c in cats:
        short, new = need[c]
        short_total += short
        new_total += new
        print(f"  {c:<13}{dev[c]:>4}{per_cat:>8}{short:>7}{new:>10}")
    print(f"  {'total':<13}{sum(dev[c] for c in cats):>4}{per_cat * len(cats):>8}{short_total:>7}{new_total:>10}")
    print(f"  'short' = questions missing from dev. 'new rows' = questions to write if they get the usual random split\n"
          f"  (about {HOLDOUT_SHARE:.0%} go to the holdout); set split=dev on the new rows to keep them all in dev, then it is 'short'.")
    answerable = sum(1 for r in rows if r["category"] in cats)
    have_un = sum(1 for r in rows if r["category"] == UNANSWERABLE)
    print(f"  unanswerable: {have_un} now; the spec wants {MIN_UNANSWERABLE:.0%} of all questions, so at least "
          f"{unanswerable_needed(answerable + new_total)} with the usual split or "
          f"{unanswerable_needed(answerable + short_total)} with every new row in dev")

    used = {n for r in rows if r["category"] in cats for n in r["ids"]}
    idle = ~notes["note_id"].isin(used)
    print(f"\n  notes no question uses as an answer: {idle.sum()} of {len(notes)} ({idle.mean():.0%})")
    print(f"  {'by kind':<20}{'notes':>6}{'unused':>8}")
    for kind, g in notes.groupby("kind"):
        print(f"  {kind:<20}{len(g):>6}{idle[g.index].sum():>8}")
    edges = [0, *LENGTH_BUCKETS, math.inf]
    labels = ([f"up to {LENGTH_BUCKETS[0]} words"]
              + [f"{a + 1}-{b} words" for a, b in zip(LENGTH_BUCKETS, LENGTH_BUCKETS[1:])]
              + [f"over {LENGTH_BUCKETS[-1]} words"])
    bucket = pd.cut(notes["words"], bins=edges, labels=labels, include_lowest=True)
    print(f"  {'by length':<20}{'notes':>6}{'unused':>8}")
    for label in labels:
        in_bucket = bucket == label
        print(f"  {label:<20}{in_bucket.sum():>6}{(in_bucket & idle).sum():>8}")


# ---- Main ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, help="default: questions_file from config.yaml")
    ap.add_argument("--notes", type=Path, help="default: <processed_dir>/notes.parquet")
    ap.add_argument("--chunks", type=Path, help="default: the chunks file named by config.yaml")
    ap.add_argument("--out", type=Path, help="default: questions_clean.csv next to the questions file")
    ap.add_argument("--verbose", action="store_true", help="one line per question")
    ap.add_argument("--allow-errors", action="store_true", help="write the output even with hard errors")
    ap.add_argument("--target-dev", type=int, default=TARGET_DEV,
                    help=f"answerable dev questions wanted, for the COVERAGE GAPS section (default {TARGET_DEV})")
    args = ap.parse_args()

    cfg = load_config()
    qpath = args.questions.expanduser() if args.questions else cfg["questions_file"]
    npath = args.notes.expanduser() if args.notes else cfg["processed_dir"] / "notes.parquet"
    cpath = args.chunks.expanduser() if args.chunks else chunks_path(cfg)
    opath = args.out.expanduser() if args.out else qpath.with_name("questions_clean.csv")
    if opath.resolve() == qpath.resolve():
        sys.exit("--out must differ from the questions file (the original is never overwritten).")
    prefix = cfg["raw_dir"].relative_to(cfg["data_root"]).as_posix() + "/"   # "raw/"

    # -- 1. Load. dtype=str + keep_default_na=False keep blanks as "" (not NaN/float).
    #    utf-8-sig also reads files saved with a BOM (Excel and Numbers add one);
    #    without it the first column would be named "﻿id" and the check would fail.
    q = pd.read_csv(qpath, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    q.columns = [c.strip() for c in q.columns]
    notes = pd.read_parquet(npath, columns=["note_id", "title", "text", "kind", "words"])
    dup_notes = notes["note_id"][notes["note_id"].duplicated()].tolist()
    if dup_notes:  # note_id is the lookup key everywhere; duplicates would break it
        sys.exit(f"notes.parquet has duplicate note_ids (e.g. {dup_notes[0]}). Re-run ingest.")
    chunk_notes = set(pd.read_parquet(cpath, columns=["note_id"])["note_id"]) if cpath.exists() else None

    required = ["id", "question", "category", "answer_note_ids", "expected_answer"]
    missing_cols = [c for c in required if c not in q.columns]
    if missing_cols:
        sys.exit(f"questions file is missing columns: {missing_cols}")
    has_keys = "key_phrases" in q.columns  # optional column switches on key-phrase mode
    if "split" not in q.columns:
        q["split"] = ""
    source_added = "source" not in q.columns
    if source_added:
        q["source"] = DEFAULT_SOURCE
    in_sha = hashlib.sha256(qpath.read_bytes()).hexdigest()[:12]

    # -- 2. Precompute per-note data once (60 questions x 569 notes adds up otherwise).
    by_id = notes.set_index("note_id")
    note_ids = list(by_id.index)
    title_words = {n: content_words(t) for n, t in by_id["title"].items()}
    text_words = {n: content_words(t) for n, t in by_id["text"].items()}
    norm_text = {n: norm(t) for n, t in by_id["text"].items()}   # for key phrase matching
    raw_text = by_id["text"].to_dict()                            # for the scorer's own rule (phrase_in)

    # -- 3. Clean, then check each question row.
    errors, warnings, rows = [], [], []
    q, actions = clean(q, build_resolver(note_ids, prefix), note_ids, has_keys, errors)
    if source_added:
        actions["no source column: every row marked human"] = q["id"].tolist()
    id_rows = id_total = id_bad_rows = id_bad_total = 0  # answer_note_ids tallies for the summary line

    for i, r in q.iterrows():
        rid = r["id"] or f"row{i + 2}"
        if not r["id"]:
            errors.append((rid, "row has no id"))
        cat = r["category"]
        ids = [x for x in r["answer_note_ids"].split(";") if x]
        expected = r["expected_answer"]
        keys = [k for k in r["key_phrases"].split(KEY_SEP) if k] if has_keys else []
        split = r["split"]
        if split not in VALID_SPLITS:
            errors.append((rid, "split must be blank, dev or holdout"))
        if r["source"] not in VALID_SOURCES:
            errors.append((rid, f"source must be {' or '.join(VALID_SOURCES)}"))

        if not r["question"]:
            errors.append((rid, "row has no question text"))
            continue

        if cat == "":
            errors.append((rid, "category is blank"))

        # answerable vs unanswerable bookkeeping
        if cat == UNANSWERABLE:
            if ids or expected or keys:
                errors.append((rid, "unanswerable but answer_note_ids/expected_answer/key_phrases not empty"))
        else:
            if not ids:
                errors.append((rid, "no answer_note_ids"))
            if has_keys:
                # KB:DECISION (§5.7) no key_phrases but an expected_answer = a judge-only question (the answer is not in
                # the notes word for word); only judge.py scores its answer, context recall skips it.
                if not keys and not expected:
                    errors.append((rid, "no key_phrases and no expected_answer (nothing can score the answer)"))
                elif not keys:
                    warnings.append((rid, "judge-only: no key_phrases, so only judge.py scores the answer "
                                          "(context recall and the phrase score skip it)"))
                if not expected:
                    warnings.append((rid, "no expected_answer (the judge and your review have no reference)"))
            elif not expected:
                errors.append((rid, "no expected_answer"))

        # note ids were repaired in clean(); whatever is not in the archive now is an error (reported there)
        valid = [n for n in ids if n in by_id.index]
        if ids:
            id_rows += 1
            id_total += len(ids)
            if len(valid) < len(ids):
                id_bad_rows += 1
                id_bad_total += len(ids) - len(valid)
        if chunk_notes is not None:
            for n in valid:
                if n not in chunk_notes:
                    errors.append((rid, f"note has no chunks (dropped when chunking?): {n}"))

        # category vs answer shape (heuristics, so warnings only)
        if cat == "list" and len(valid) == 1:
            warnings.append((rid, "list question with a single answer note (heuristic)"))
        if cat == "fact" and len(valid) > 1:
            warnings.append((rid, "fact question with several answer notes (heuristic)"))
        if cat == "multi-note" and len(valid) < 2:
            warnings.append((rid, "multi-note question with fewer than 2 answer notes (heuristic)"))
        if cat == "pick" and has_keys and keys and not any(re.search(r"\d", k) for k in keys):
            warnings.append((rid, "pick question but no key phrase has a digit/date (heuristic)"))

        # legacy mode (no key_phrases column): expected_answer holds |-separated phrases, all must appear
        if not has_keys and cat != UNANSWERABLE and expected:
            phrases = [p.strip() for p in expected.split(KEY_SEP) if p.strip()]
            if max(len(p) for p in phrases) > MAX_ANSWER_CHARS:
                warnings.append((rid, "an expected_answer phrase is long: the substring scorer will almost "
                                      "never match; use shorter phrases"))
            asks_link = any(w in r["question"].lower() for w in ("link", "url", "website", "code"))
            if expected.lower().startswith("http") and not asks_link:
                warnings.append((rid, "expected_answer is a URL but the question does not ask for a link"))
            if min(len(norm(p)) for p in phrases) <= SHORT_ANSWER_CHARS:
                warnings.append((rid, "an expected_answer phrase is very short: it is matched as a whole word, "
                                      "so a reworded reply may miss it"))
            for j, p in enumerate(phrases, start=1):
                if not norm(p):
                    errors.append((rid, f"phrase {j} has no letters or digits"))
                elif valid:  # id problems are already reported; without a valid note there is no text to check
                    check_phrase(rid, f"phrase {j}", p, valid, norm_text, raw_text, errors, warnings)

        # key-phrase mode: check each phrase (by position only, never printing its text)
        if has_keys and cat != UNANSWERABLE and keys:
            if len(keys) > MAX_KEYS:
                warnings.append((rid, f"{len(keys)} key phrases: all must appear, so each extra "
                                      "one is another way to fail"))
            for j, k in enumerate(keys, start=1):
                nk = norm(k)
                if not nk:
                    errors.append((rid, f"key {j} has no letters or digits"))
                    continue
                if len(k) > MAX_KEY_CHARS:
                    warnings.append((rid, f"key {j} is over {MAX_KEY_CHARS} characters: easy for a model to reword"))
                if len(nk) < MIN_KEY_CHARS:
                    warnings.append((rid, f"key {j} is under {MIN_KEY_CHARS} characters once normalized: "
                                          "a substring test also matches it inside other words or numbers"))
                if k.endswith((".", ",", ";", ":", "!", "?")):
                    warnings.append((rid, f"key {j} ends in punctuation (ignored by the matching rule)"))
                if valid:  # id problems are already reported; without a valid note there is no text to check
                    check_phrase(rid, f"key {j}", k, valid, norm_text, raw_text, errors, warnings)

        # the question names the answer note's file: a giveaway for keyword search
        for n in valid:
            base = Path(n).stem
            if len(norm(base)) >= MIN_FILENAME_CHARS and norm(base) in norm(r["question"]):
                warnings.append((rid, f"question contains the filename of answer note {n}"))

        # overlap scores (answerable questions with valid ids only)
        title_ov = novel = None
        qw = content_words(r["question"])
        if cat != UNANSWERABLE and valid and qw:
            # overlap with the best-matching answer note's title (see title_overlap)
            title_ov = max(title_overlap(qw, title_words[n]) for n in valid)
            # share of question topic words that appear in NONE of the answer notes' text
            vocab = set().union(*(text_words[n] for n in valid))
            novel = len(qw - vocab) / len(qw)

        # unanswerable questions: does any note contain ALL the question's topic words?
        if cat == UNANSWERABLE and qw:
            hits = [n for n in note_ids if qw <= text_words[n]]
            if hits:
                shown = "; ".join(hits[:3]) + (" ..." if len(hits) > 3 else "")
                warnings.append((rid, f"unanswerable, but {len(hits)} note(s) contain all its "
                                      f"topic words - grep to confirm: {shown}"))

        rows.append(dict(idx=i, id=rid, category=cat, question=r["question"], ids=valid, split=split,
                         source=r["source"], n_keys=len(keys), title_ov=title_ov, novel=novel, qw=qw))

    # categories come from the file itself; check the label set looks sane
    counts = Counter(r["category"] for r in rows if r["category"])
    categories = sorted(counts, key=lambda c: (c == UNANSWERABLE, c))   # unanswerable last
    total = sum(counts.values()) or 1
    if not CATEGORY_RANGE[0] <= len(categories) <= CATEGORY_RANGE[1]:
        warnings.append(("categories", f"{len(categories)} categories found; the spec wants "
                                       f"{CATEGORY_RANGE[0]}-{CATEGORY_RANGE[1]}: {', '.join(categories)}"))
    for a in range(len(categories)):
        for b in range(a + 1, len(categories)):
            x, y = categories[a], categories[b]
            if norm(x) == norm(y) or get_close_matches(x, [y], n=1, cutoff=TYPO_CUTOFF):
                rare = min((x, y), key=counts.get)
                warnings.append(("categories", f"'{x}' and '{y}' look like one label typed two ways "
                                               f"(rarer: '{rare}', {counts[rare]} row(s))"))

    # duplicate ids (only IDs are printed)
    for k, v in Counter(q["id"][q["id"] != ""]).items():
        if v > 1:
            errors.append((k, "duplicate id"))

    # duplicate question text (compared after lowercasing and dropping punctuation)
    seen = Counter()
    for row in rows:
        key = re.sub(r"\W+", " ", row["question"].lower())
        seen[key] += 1
        if seen[key] == 2:
            warnings.append((row["id"], "duplicate question text"))

    # -- 4. Splits. Pinned rows (non-empty split) are never touched.
    n_pinned = sum(bool(r["split"]) for r in rows)
    n_assigned, assigned_note = 0, ""
    if errors and not args.allow_errors:
        assigned_note = "skipped: fix the hard errors first"
    else:
        ok_idx = [r["idx"] for r in rows if r["category"] and r["split"] in VALID_SPLITS]
        n_assigned = assign_splits(q, ok_idx)
        for r in rows:
            r["split"] = q.at[r["idx"], "split"]
        if not n_assigned:
            assigned_note = "nothing to assign: every question already has a split"

    # cross-row checks that need the final splits
    note_splits = defaultdict(set)
    for r in rows:
        for n in r["ids"]:
            note_splits[n].add(r["split"])
    shared = sorted(n for n, s in note_splits.items() if {"dev", "holdout"} <= s)
    if shared:
        warnings.append(("splits", f"{len(shared)} answer note(s) used in both dev and holdout "
                                   f"(leakage risk), e.g. {'; '.join(shared[:3])}"))
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            x, y = rows[a]["qw"], rows[b]["qw"]
            if x and y and len(x & y) / len(x | y) >= NEAR_DUP_JACCARD:
                diff = " (different splits)" if rows[a]["split"] != rows[b]["split"] else ""
                warnings.append((rows[b]["id"], f"near-duplicate of {rows[a]['id']}{diff}"))
    by_cat_split = Counter((r["category"], r["split"]) for r in rows if r["split"])
    for c in categories:
        n_split = sum(by_cat_split[(c, s)] for s in ("dev", "holdout"))
        if n_split >= 2 * MIN_PER_SPLIT:
            for s in ("dev", "holdout"):
                if by_cat_split[(c, s)] < MIN_PER_SPLIT:
                    warnings.append(("splits", f"{c} has under {MIN_PER_SPLIT} {s} question(s)"))

    # -- 5. Write the clean file (never the input path).
    out_sha = None
    wrote = not errors or args.allow_errors
    if wrote:
        base = ["id", "question", "category", "answer_note_ids", "expected_answer"]
        cols = base + (["key_phrases"] if has_keys else []) + ["split", "source"]
        cols += [c for c in q.columns if c not in cols]   # unknown extra columns go last
        q[cols].to_csv(opath, index=False, encoding="utf-8", lineterminator="\n")
        out_sha = hashlib.sha256(opath.read_bytes()).hexdigest()[:12]

    # -- 6. Report.
    print(f"questions file : {qpath.name}  (sha256 {in_sha})")
    if wrote:
        print(f"clean file     : {opath.name}  (sha256 {out_sha})  <- hash to log with results")
    else:
        print("clean file     : NOT written (hard errors; use --allow-errors to write anyway)")
    print(f"rows           : {len(q)} filled")
    print(f"notes          : {len(notes)}")
    print(f"scoring mode   : {'key_phrases' if has_keys else 'expected_answer, | separated, all must appear (no key_phrases column)'}")
    if id_bad_total:
        print(f"answer_note_ids: {id_bad_total} of {id_total} id(s) not found, in {id_bad_rows} of {id_rows} rows")
    else:
        print(f"answer_note_ids: all valid ({id_total} id(s) in {id_rows} rows)")
    if chunk_notes is None:
        print(f"chunks         : {cpath.name} not found, chunk coverage not checked")

    print(f"\nCLEANING ACTIONS ({len(actions)} kinds)")
    for what, rids in actions.items():
        uniq = list(dict.fromkeys(rids))
        more = " ..." if len(uniq) > SHOWN_IDS else ""
        print(f"  {what:<48}{len(rids):>3}  rows: {', '.join(uniq[:SHOWN_IDS])}{more}")
    if not actions:
        print("  none (file was already clean)")

    print(f"\nHARD ERRORS ({len(errors)})  - fix before running evaluate.py")
    show(errors)

    print(f"\nWARNINGS ({len(warnings)})")
    show(warnings)

    print("\nCATEGORIES")
    for c in categories:
        n = counts[c]
        flag = f"   <- under {MIN_PER_CATEGORY}: per-category scores will be noise" if n < MIN_PER_CATEGORY else ""
        print(f"  {c:<13}{n:>3}  {n / total:>4.0%}{flag}")

    if rows:
        print("\nSOURCE (who wrote each question)")
        print(pd.crosstab(pd.Series([r["source"] or "(blank)" for r in rows], name="source"),
                          pd.Series([r["split"] or "unassigned" for r in rows], name="split"), margins=True).to_string())

    report_gaps(rows, categories, notes, args.target_dev)

    if has_keys:
        answerable = [r for r in rows if r["category"] and r["category"] != UNANSWERABLE]
        with_keys = [r for r in answerable if r["n_keys"] > 0]
        print("\nKEY PHRASES")
        print(f"  answerable questions with key_phrases : {len(with_keys)}/{len(answerable)}")
        if with_keys:
            print(f"  median phrases per question           : "
                  f"{statistics.median(r['n_keys'] for r in with_keys):g}")

    scored = [r for r in rows if r["title_ov"] is not None]
    print("\nBIAS CHECKS (answerable questions)")
    if scored:
        echo = [r for r in scored if r["title_ov"] >= ECHO_THRESHOLD]
        share = len(echo) / len(scored)
        verdict = "  <- above limit: too many easy title-matches" if share > MAX_ECHO_SHARE else ""
        print(f"  echo the note title      : {len(echo)}/{len(scored)} = {share:.0%} "
              f"(limit {MAX_ECHO_SHARE:.0%}){verdict}")
        print(f"  median 'novel' share     : {statistics.median(r['novel'] for r in scored):.2f} "
              "(question words absent from the answer note; higher = more paraphrased)")

        used = Counter(n for r in scored for n in r["ids"])
        quotes_q = [r for r in scored if any(by_id.loc[n, "kind"] == "quotes" for n in r["ids"])]
        long_q = [r for r in scored if any(by_id.loc[n, "words"] > LONG_NOTE_WORDS for n in r["ids"])]
        over = sorted(n for n, c in used.items() if c >= OVERUSED_NOTE)
        print(f"  distinct answer notes    : {len(used)} across {len(scored)} questions")
        print(f"  notes used {OVERUSED_NOTE}+ times      : {len(over)}"
              + (f"   e.g. {'; '.join(over[:3])}" if over else ""))
        print(f"  answer in a quotes note  : {len(quotes_q)}   (matters for the kind=personal experiment)")
        print(f"  answer in a long note    : {len(long_q)}   (notes over {LONG_NOTE_WORDS} words; "
              f"{(notes['words'] > LONG_NOTE_WORDS).mean():.0%} of all notes)")
        print(f"  multi-note answers       : {sum(len(r['ids']) > 1 for r in scored)}")
    else:
        print("  no answerable questions with valid note ids to score yet")

    # question shape: counts only
    if rows:
        wlens = [len(r["question"].split()) for r in rows]
        med = statistics.median(wlens)
        mad = statistics.median(abs(w - med) for w in wlens)
        odd = [r["id"] for r, w in zip(rows, wlens) if mad and abs(w - med) > 3 * mad]
        print("\nQUESTION SHAPE")
        print(f"  words per question       : median {med:g}, min {min(wlens)}, max {max(wlens)}"
              + (f"   outliers: {', '.join(odd[:SHOWN_IDS])}" if odd else ""))
        print(f"  without a '?'            : {sum('?' not in r['question'] for r in rows)}")
        print(f"  with non-ASCII characters: {sum(not r['question'].isascii() for r in rows)}")
        # first word of each question; letters only, so "What's" and "What" both count as "what"
        firsts = Counter((re.findall(r"[a-z]+", r["question"].lower()) or ["?"])[0] for r in rows)
        top = ", ".join(f"{w} {n / len(rows):.0%}" for w, n in firsts.most_common(4))
        print(f"  most common first words  : {top}")

    n_q, n_un = len(rows), counts.get(UNANSWERABLE, 0)
    print("\nSPEC MINIMUMS AND SPLITS")
    print(f"  at least {MIN_QUESTIONS} questions       : {n_q}  {'ok' if n_q >= MIN_QUESTIONS else 'BELOW'}")
    if n_q:
        print(f"  at least {MIN_UNANSWERABLE:.0%} unanswerable    : {n_un / n_q:.0%}  "
              f"{'ok' if n_un / n_q >= MIN_UNANSWERABLE else 'BELOW'}")
    print(f"  split assignment         : {n_pinned} pinned, {n_assigned} newly assigned"
          + (f" ({assigned_note})" if assigned_note else ""))
    split_counts = Counter(r["split"] or "unassigned" for r in rows)
    print("  splits                   : " + (", ".join(f"{k} {v}" for k, v in sorted(split_counts.items())) or "-"))
    if rows:
        tab = pd.crosstab(pd.Series([r["category"] for r in rows], name="category"),
                          pd.Series([r["split"] or "unassigned" for r in rows], name="split"))
        print(tab.to_string())

    if args.verbose:
        print("\nPER QUESTION  (id, category, split, title_overlap, novel, keys)")
        for r in rows:
            t = "  -  " if r["title_ov"] is None else f"{r['title_ov']:.2f}"
            nv = "  -  " if r["novel"] is None else f"{r['novel']:.2f}"
            print(f"  {r['id']:<8}{r['category']:<14}{r['split'] or '-':<9}{t:>6}{nv:>7}{r['n_keys']:>5}")

    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
