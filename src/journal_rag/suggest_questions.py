"""suggest_questions.py - have a local model propose new evaluation questions for you to accept or reject.

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.suggest_questions --dry-run          # the plan, no model calls
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.suggest_questions --per-category 3   # a small pilot
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.suggest_questions                    # the whole shortfall
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.suggest_questions --resume RUN_ID    # top up an interrupted run

How many it proposes: the same shortfall prep_questions prints under COVERAGE GAPS (new rows needed to reach
--target-dev answerable dev questions with the usual dev/holdout split), times --margin because some proposals will be
rejected. --per-category N replaces that with N per category, for a pilot or for comparing two models on the same notes
(same --seed, same notes).

Each call shows the model one note (two for list and multi-note) in the owner's voice, a category rule and a few of your
own dev questions of that category as style examples, and asks for one question as JSON. Notes come from the ones no
question uses yet, longer and quote notes more often. Long notes are shown as a random window, so answers deep inside
a note get asked about too.

Output: <data>/eval/suggestions/<run_id>.csv, one row per proposal, written as it goes (an interrupted run keeps what it
has; --resume tops it up). Columns id..needs match questions.csv, so accepted rows can be pasted in; `source` is llm,
`split` is blank so prep_questions assigns it. You fill `decision` (accept or reject) and may edit any cell first.

Privacy: it runs only against local Ollama models and refuses cloud-tagged ones. The sheet holds question text and stays
in the private data folder; the terminal shows ids, counts and timings only.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import math
import re
import sys
import time

import numpy as np
import ollama
import pandas as pd

from journal_rag.config import load_config
from journal_rag.prep_questions import (
    dev_shortfall,
    KEY_SEP,
    TARGET_DEV,
    UNANSWERABLE,
    unanswerable_needed,
)

MODEL = "gemma4:12b"
SEED = 42
MARGIN = 1.7              # propose this many times the new rows needed; some will be rejected or skipped
MIN_WORDS = 60            # shorter notes make poor targets
BULKY_WORDS = 300         # notes longer than this, and quote notes, are picked twice as often
MAX_WORDS = 1000          # notes longer than this are shown as a random window of this many words
EXAMPLES = 3              # your own dev questions of the category shown as style examples
NEIGHBOURS = 5            # list / multi-note: the second note is one of the seed note's nearest this many
MAX_PHRASES = 5
TEMPERATURE = 0.7
NUM_CTX = 8192
MAX_ERRORS_IN_A_ROW = 5
GROUPED = {"list": 2, "multi-note": 2}   # notes shown per call; every other category gets one
SHEET_COLS = ["id", "question", "category", "answer_note_ids", "expected_answer", "split", "source", "needs",
              "decision", "comment", "shown_notes", "model", "run_id"]
ACCEPTED = {"accept"}

# KB:LIMIT (owner's choice) the phrases a model returns are not checked against the note text; the judge model scores answers.
# KB:LIMIT an unanswerable proposal is only known not to be answered by the note shown. Another note may answer it:
# prep_questions warns when every topic word of an unanswerable question appears in some note.
SYSTEM = """\
You write test questions for a personal-notes search system. The notes' owner will ask these questions later, so
write them the way they would: first person, casual, specific. Never say "the note", "the passage" or "the text".

You get numbered notes and a CATEGORY. Write exactly one question of that category that the notes can answer.

Rules
1. Answerable from the given notes alone. No outside knowledge.
2. Do not reuse the note's title or filename. Paraphrase its distinctive wording; a question that repeats the
   title is too easy.
3. expected_answer is 1-4 short phrases (40 characters at most each) copied EXACTLY, character for character,
   from the notes: the words a correct answer must contain. Prefer names, numbers, dates and rare words.
   Never a sentence, never a reworded phrase.
4. The question must stand alone: no "this", "that book", "the above".
5. If the notes can't support a good question of this category, reply {"skip": "<reason>"} instead of forcing one.
"""
# KB:DECISION written from what prep_questions checks (e.g. it warns on a list question with one answer note); edit to match
# your own definitions. Only the rule of the category being asked is sent. A category with no rule here is not proposed.
RULES = {
    "fact": "One specific, checkable detail from one note: a name, number, date or place.",
    "list": "Asks for 2-5 items the notes name. Each item is one expected phrase.",
    "multi-note": ("Needs a detail from each of two or more notes, combined (compare, connect, total). No single note can "
                   "answer it. At least one expected phrase from each note used."),
    "opinion": ("Asks what I thought, felt, decided or concluded about something. Expected phrases are the note's own "
                "key words for that view, not a paraphrase."),
    "pick": ("Asks me to choose one item by a date, number or rank (first, most, which of A or B). The expected "
             "phrases include that date or number."),
    UNANSWERABLE: ("Exception to rules 1, 3 and 5: the notes must NOT contain the answer, and you still write the question "
                   "(never reply with skip). Pick a kind of detail that is plainly missing from the notes (a price, a name, "
                   "a time, a reason) and ask about it as if it were there. Before replying, search the notes for the "
                   "answer; if it is anywhere in them, pick another detail. Reply with an empty expected_answer and an "
                   "empty note_numbers."),
}
SCHEMA = {"type": "object", "properties": {
    "skip": {"type": "string"},
    "question": {"type": "string"},
    "note_numbers": {"type": "array", "items": {"type": "integer"}},
    "expected_answer": {"type": "array", "items": {"type": "string"}},
}}


def system_prompt(category, examples):
    out = SYSTEM + f"\nCATEGORY RULE ({category})\n{RULES[category]}\n"
    if examples:
        out += ("\nReal questions of this category from the owner's own file, for style only; do not copy their "
                "topics:\n" + "\n".join(f"- {e}" for e in examples) + "\n")
    return out + '\nReply with JSON only: {"question": "...", "note_numbers": [1], "expected_answer": ["...", "..."]}'


def window(text, rng):
    """The note, or a random run of MAX_WORDS words of it (layout kept) when it is longer."""
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    if len(spans) <= MAX_WORDS:
        return text
    start = int(rng.integers(len(spans) - MAX_WORDS + 1))
    return text[spans[start][0]:spans[start + MAX_WORDS - 1][1]]


def weights(pool):
    return (1 + (pool["words"] > BULKY_WORDS) + (pool["kind"] == "quotes")).to_numpy(float)


# Mean chunk vector per note, normalized: lets list / multi-note pair a note with a similar one. Needs the embedding cache.
def note_matrix(cfg):
    from journal_rag.embed import load_or_build  # lazy: importing embed pulls in torch
    chunks, vecs = load_or_build(cfg)
    note_ids = chunks["note_id"].to_numpy()
    order = list(pd.unique(note_ids))
    mat = np.stack([vecs[note_ids == n].mean(axis=0) for n in order])
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return {n: i for i, n in enumerate(order)}, mat


# Picks the notes for every call up front (deterministic for a seed), each note at most once. Categories take turns, so
# a short supply of notes is shared out evenly and an interrupted run is still balanced.
# Returns [(category, [note_id, ...]), ...].
def build_jobs(plan, pool, taken, rng, index, mat):
    taken = set(taken)
    out, closed = [], set()   # closed: categories that ran out of usable notes
    for turn in range(max(plan.values(), default=0)):
        for cat in sorted(plan):
            if turn >= plan[cat] or cat in closed:
                continue
            avail = pool[~pool["note_id"].isin(taken)]
            if cat == UNANSWERABLE:   # KB:GOTCHA absence cannot be judged from a window: the unseen rest of the note may answer it
                avail = avail[avail["words"] <= MAX_WORDS]
            if GROUPED.get(cat, 1) == 1:
                if avail.empty:
                    closed.add(cat)
                    continue
                w = weights(avail)
                ids = [avail["note_id"].iloc[rng.choice(len(avail), p=w / w.sum())]]
            else:
                avail = avail[avail["note_id"].isin(index)]
                if len(avail) < 2:
                    closed.add(cat)
                    continue
                w = weights(avail)
                seed = avail["note_id"].iloc[rng.choice(len(avail), p=w / w.sum())]
                others = avail[avail["note_id"] != seed]["note_id"]
                sims = mat[[index[n] for n in others]] @ mat[index[seed]]
                near = others.iloc[np.argsort(-sims)[:NEIGHBOURS]].tolist()
                ids = [seed, near[int(rng.integers(len(near)))]]
            taken.update(ids)
            out.append((cat, ids))
    return out


# Turns the model's JSON into a proposal, or says why not. note_numbers say which shown notes the question really needs.
def parse(raw, category, n_shown):
    try:
        data = json.loads(raw)
    except ValueError:
        return None, "not json"
    if not isinstance(data, dict):
        return None, "not json"
    if data.get("skip"):
        return None, "skipped"
    question = str(data.get("question") or "").strip()
    if not question:
        return None, "no question"
    if category == UNANSWERABLE:
        # KB:GOTCHA a model that fills in expected_answer here has found the answer in the note, so the question is answerable
        if data.get("expected_answer"):
            return None, "unanswerable but answered"
        return dict(question=question, numbers=[], phrases=[]), None
    phrases = [str(p).replace(KEY_SEP, " ").strip() for p in data.get("expected_answer") or []]
    phrases = [p for p in phrases if p][:MAX_PHRASES]
    if not phrases:
        return None, "no phrases"
    numbers = [1] if n_shown == 1 else sorted({n for n in data.get("note_numbers") or []
                                               if isinstance(n, int) and 1 <= n <= n_shown})
    if not numbers:
        return None, "no note numbers"
    if category == "multi-note" and len(numbers) < 2:
        return None, "multi-note used one note"
    return dict(question=question, numbers=numbers, phrases=phrases), None


# KB:GOTCHA a model asked to write an unanswerable question often writes one the note answers (4 of 6 in a trial), so each
# unanswerable proposal gets a second, separate call asking only "do these notes answer it?". Only the note(s) shown are
# checked; another note in the archive may still answer it, which prep_questions flags when you run it on the merged file.
VERIFY_SYSTEM = ("You check test questions for a personal-notes search system. Given notes and a question, decide whether "
                 "the notes contain the answer. Say true only if the notes state it (directly or by simple arithmetic), "
                 'otherwise false. Reply with JSON only: {"answered": true, "evidence": "<short quote>"} or '
                 '{"answered": false, "evidence": ""}')
VERIFY_SCHEMA = {"type": "object", "properties": {"answered": {"type": "boolean"}, "evidence": {"type": "string"}}}


def answered_by(client, model, shown, question, state):
    """True if the model finds the answer in the shown notes (an unreadable reply counts as true, to be safe)."""
    raw = ask(client, model, VERIFY_SYSTEM, f"NOTES:\n{shown}\n\nQUESTION: {question}", state,
              schema=VERIFY_SCHEMA, temperature=0.0)
    try:
        return bool(json.loads(raw).get("answered", True))
    except (ValueError, AttributeError):
        return True


def ask(client, model, system, user, state, schema=SCHEMA, temperature=TEMPERATURE):
    kwargs = dict(model=model, format=schema, options={"temperature": temperature, "num_ctx": NUM_CTX},
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    if state["think_arg"]:
        kwargs["think"] = False   # KB:GOTCHA thinking mode ran for minutes in generate.py; a model without it may reject the argument
    try:
        r = client.chat(**kwargs)
    except ollama.ResponseError as e:
        if not (state["think_arg"] and "think" in str(e).lower()):
            raise
        state["think_arg"] = False
        del kwargs["think"]
        r = client.chat(**kwargs)
    return re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S).strip()


def ensure_local(client, name):
    # KB:PRIVACY a cloud-tagged model sends the prompt (note text) to a hosted service; this project never does that.
    if "cloud" in name.lower():
        sys.exit(f"{name!r} looks like a cloud model: note text would leave this laptop. Pick a local model.")
    installed = [m.model for m in client.list().models]
    if name not in installed and f"{name}:latest" not in installed:
        sys.exit(f"model {name!r} is not installed. Installed: {', '.join(installed)}. "
                 f"Pull it with `ollama pull {name}` or pass --model.")
    if getattr(client.show(name), "remote_host", None):
        sys.exit(f"{name!r} runs on a remote host: note text would leave this laptop. Pick a local model.")


def read_sheets(sheet_dir):
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(sheet_dir.glob("*.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=SHEET_COLS)


def ids_in(cells):
    return {n for cell in cells for n in str(cell).split(";") if n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL, help=f"a local Ollama model (default {MODEL})")
    ap.add_argument("--per-category", type=int, metavar="N", help="propose N per category instead of the shortfall plan")
    ap.add_argument("--categories", nargs="*", help="only these categories")
    ap.add_argument("--margin", type=float, default=MARGIN, help=f"multiplier on the shortfall (default {MARGIN})")
    ap.add_argument("--target-dev", type=int, default=TARGET_DEV, help=f"answerable dev questions wanted (default {TARGET_DEV})")
    ap.add_argument("--min-words", type=int, default=MIN_WORDS, help=f"skip notes shorter than this (default {MIN_WORDS})")
    ap.add_argument("--seed", type=int, default=SEED, help="changes which notes are picked")
    ap.add_argument("--resume", metavar="RUN_ID", help="add to an earlier sheet until the plan is met")
    ap.add_argument("--dry-run", action="store_true", help="show the plan and stop")
    args = ap.parse_args()

    cfg = load_config()
    qpath = cfg["questions_file"].with_name("questions_clean.csv")   # KB:SPEC prep_questions writes it here
    if not qpath.exists():
        sys.exit(f"{qpath.name} not found next to the questions file. Run prep_questions first.")
    q = pd.read_csv(qpath, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "source" not in q.columns:
        q["source"] = "human"
    notes = pd.read_parquet(cfg["processed_dir"] / "notes.parquet", columns=["note_id", "text", "kind", "words"])
    sheet_dir = cfg["data_root"] / "eval" / "suggestions"
    sheets = read_sheets(sheet_dir)

    # -- the plan: how many proposals per category
    cats = sorted(c for c in q["category"].unique() if c and c != UNANSWERABLE)
    per_cat, need = dev_shortfall(Counter(q.loc[q["split"] == "dev", "category"]), cats, args.target_dev)
    answerable, have_un = int(q["category"].isin(cats).sum()), int((q["category"] == UNANSWERABLE).sum())
    new_total = sum(new for _, new in need.values())
    wanted = {c: new for c, (_, new) in need.items()}
    wanted[UNANSWERABLE] = max(0, unanswerable_needed(answerable + new_total) - have_un)
    plan = {c: math.ceil(n * args.margin) for c, n in wanted.items()}
    if args.per_category is not None:
        plan = {c: args.per_category for c in plan}
    if args.categories:
        plan = {c: n for c, n in plan.items() if c in args.categories}
    no_rule = [c for c in plan if c not in RULES]
    if no_rule:
        print(f"no rule in RULES for: {', '.join(no_rule)} (skipped)")
        plan = {c: n for c, n in plan.items() if c in RULES}

    run_id = args.resume or datetime.now().strftime("%Y%m%dT%H%M%S")
    path = sheet_dir / f"{run_id}.csv"
    done, taken = Counter(), set()
    if args.resume:
        if not path.exists():
            sys.exit(f"{path.name} not found in {sheet_dir.name}/.")
        prev = pd.read_csv(path, dtype=str, keep_default_na=False)
        done, taken = Counter(prev["category"]), ids_in(prev["shown_notes"])
        plan = {c: max(0, n - done[c]) for c, n in plan.items()}

    # -- which notes may be used: no question answers from them yet, nor an accepted proposal in any earlier sheet
    accepted = sheets[sheets["decision"].str.strip().str.lower().isin(ACCEPTED)] if len(sheets) else sheets
    used = ids_in(q.loc[q["category"].isin(cats), "answer_note_ids"]) | ids_in(accepted["answer_note_ids"])
    pool = notes[~notes["note_id"].isin(used | taken) & (notes["words"] >= args.min_words)].reset_index(drop=True)

    print(f"model {args.model}, run {run_id}, seed {args.seed}: {len(pool)} usable notes of {len(notes)}")
    print(f"  {'category':<13}{'wanted':>7}{'to propose':>11}" + ("   (already in the sheet)" if args.resume else ""))
    for c in sorted(plan):
        print(f"  {c:<13}{wanted.get(c, 0):>7}{plan[c]:>11}" + (f"   {done[c]}" if args.resume else ""))
    if args.dry_run or not any(plan.values()):
        print("dry run: nothing sent to a model." if args.dry_run else "nothing to propose.")
        return

    client = ollama.Client(timeout=900)
    ensure_local(client, args.model)   # before the slower loading below, so a wrong name fails at once
    rng = np.random.default_rng(args.seed)
    index = mat = None
    if any(GROUPED.get(c, 1) > 1 and n for c, n in plan.items()):
        index, mat = note_matrix(cfg)
    jobs = build_jobs(plan, pool, taken, rng, index, mat)
    planned = Counter(c for c, _ in jobs)
    short = {c: n - planned[c] for c, n in plan.items() if n > planned[c]}
    if short:
        print("not enough usable notes for: " + ", ".join(f"{c} ({n} fewer)" for c, n in short.items()))

    text_of = notes.set_index("note_id")["text"]
    humans = q[(q["split"] == "dev") & (q["source"] == "human")]
    state = {"think_arg": True}
    next_n = 1 + max([int(m.group(1)) for i in [*q["id"], *sheets.get("id", [])] if (m := re.fullmatch(r"g(\d+)", str(i)))],
                     default=0)
    made, why, errors = Counter(), Counter(), 0
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "a", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, fieldnames=SHEET_COLS, lineterminator="\n")
            if new_file:
                out.writeheader()
            for n, (cat, ids) in enumerate(jobs, 1):
                pool_q = humans.loc[humans["category"] == cat, "question"].tolist()
                examples = [pool_q[i] for i in rng.permutation(len(pool_q))[:EXAMPLES]]
                shown = "\n\n".join(f"[{i}] {window(text_of[nid], rng)}" for i, nid in enumerate(ids, 1))
                t0 = time.perf_counter()
                try:
                    raw = ask(client, args.model, system_prompt(cat, examples), f"CATEGORY: {cat}\nNOTES:\n{shown}", state)
                    rec, reason = parse(raw, cat, len(ids))
                    if rec is not None and cat == UNANSWERABLE and answered_by(client, args.model, shown, rec["question"], state):
                        rec, reason = None, "notes answer it"
                    errors = 0
                except Exception as e:   # a stalled or dropped call loses one proposal, not the run
                    errors += 1
                    why[(cat, "model error")] += 1
                    print(f"  [{n}/{len(jobs)}] {cat:<13} model error ({type(e).__name__})")
                    if errors >= MAX_ERRORS_IN_A_ROW:
                        sys.exit(f"{errors} model errors in a row; is Ollama running? Re-run with --resume {run_id}.")
                    continue
                if rec is None:
                    why[(cat, reason)] += 1
                    print(f"  [{n}/{len(jobs)}] {cat:<13} no proposal ({reason})")
                    continue
                pid = f"g{next_n:03d}"
                next_n += 1
                out.writerow(dict(
                    id=pid, question=rec["question"], category=cat,
                    answer_note_ids=";".join(ids[i - 1] for i in rec["numbers"]),
                    expected_answer=KEY_SEP.join(rec["phrases"]), split="", source="llm",
                    needs="" if cat == UNANSWERABLE else ("all" if len(rec["numbers"]) > 1 else "any"),
                    decision="", comment="", shown_notes=";".join(ids), model=args.model, run_id=run_id))
                f.flush()
                made[cat] += 1
                print(f"  [{n}/{len(jobs)}] {cat:<13} {pid}  {time.perf_counter() - t0:.0f}s")
    except KeyboardInterrupt:
        print(f"\ninterrupted; what was written is kept. Continue with --resume {run_id}")
        sys.exit(130)

    print(f"\nproposals this run: {sum(made.values())}   " + ", ".join(f"{c} {n}" for c, n in sorted(made.items())))
    if why:
        print("no proposal: " + ", ".join(f"{c} {r} x{n}" for (c, r), n in sorted(why.items())))
    print(f"sheet: {path}")
    print("next: open it in a spreadsheet and write accept or reject in `decision` for every row (edit a cell first to "
          "change the wording). Paste the accepted rows into questions.csv, then run prep_questions: it assigns the split.")


if __name__ == "__main__":
    main()
