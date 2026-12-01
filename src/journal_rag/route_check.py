"""route_check.py - can a local model tell a question's type from the question alone? (spec §7, routing proposal)

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.route_check                    # dev questions, the answer model
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.route_check --repeat 2         # ask twice, count label flips
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.route_check --model qwen3.5:9b

Routing would send each question down a path for its type (a list gets its whole note, a pick question date-ordered
passages, a multi-note question sub-questions). That only works if the type can be told before retrieval, from the
question text alone. This asks the model for a label per answerable question of questions_clean.csv and scores it
against the category you gave the question: accuracy, a confusion table, and which ids were misrouted.

Unanswerable questions are not scored (the router cannot know the notes lack the answer); the labels it gives them
are counted, since they would go down one of the paths anyway. Nothing is retrieved or generated.

Privacy: local Ollama models only. The terminal and eval/routing/<timestamp>_<model>.csv get ids, categories and
labels only, never question text.
"""
import argparse
import hashlib
import json
import sys
import time

import ollama
import pandas as pd

from journal_rag.config import load_config, RESULTS_PATH
from journal_rag.judge import slug, unload_others
from journal_rag.prep_questions import UNANSWERABLE
from journal_rag.suggest_questions import ask, ensure_local

# KB:SPEC (§5.7) the router's labels are the answerable categories; unanswerable is decided by the notes, not the question.
LABELS = ("fact", "pick", "list", "multi-note", "opinion")
TEMPERATURE = 0.0
ATTEMPTS = 2   # a reply that is not valid JSON with a known label is asked once more, then logged as ""
ROUTING_DIR = RESULTS_PATH.parent / "routing"

# KB:DECISION the definitions say what the question asks for, not where the answer sits in the notes (§5.7 defines list
# and multi-note by the notes), because the router sees the question only. Where the two differ is what this measures.
SYSTEM = """You sort questions that a person asks about their own private notes (a journal, logs, lists, ideas).
You see only the question. Pick the one type that best describes what the question asks for:

fact - one specific value or detail: a number, name, date, place, amount or setting.
pick - one item chosen among several occurrences: the latest, first, most recent, heaviest, best, longest, current one.
list - several items that belong together: all the things in a routine, plan, set, collection or list.
multi-note - an answer that combines things written at different times or places: a comparison, a change over time,
    a count of how often something happened, or facts that must be put together.
opinion - what the person thought, felt, believed, preferred or concluded about something.

Reply with JSON only."""

SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": list(LABELS)}}, "required": ["label"]}
PROMPT_SHA = hashlib.sha256((SYSTEM + json.dumps(SCHEMA)).encode()).hexdigest()[:12]


def route(client, model, question, state):
    """The model's label for one question, or "" after ATTEMPTS replies that do not parse."""
    for _ in range(ATTEMPTS):
        raw = ask(client, model, SYSTEM, f"QUESTION: {question}", state, schema=SCHEMA, temperature=TEMPERATURE)
        try:
            label = str(json.loads(raw).get("label", "")).strip().lower()
        except json.JSONDecodeError:
            continue
        if label in LABELS:
            return label
    return ""


def report(df, preds):
    """Accuracy, per-category recall, confusion table and misrouted ids (first repeat), plus flips across repeats."""
    first = preds[0]
    scored = df["category"] != UNANSWERABLE
    s = df[scored]
    right = first[scored] == s["category"]
    print(f"\nanswerable questions: {len(s)}; routed to their own category: {right.mean():.1%} ({right.sum()} of {len(s)})")
    print(f"\n  {'category':<12}{'n':>3}  {'right':>6}")
    for c in LABELS:
        m = s["category"] == c
        if m.any():
            print(f"  {c:<12}{m.sum():>3}  {right[m].mean():6.0%}")
    table = pd.crosstab(s["category"], first[scored].replace("", "(error)"), rownames=["given"], colnames=["routed"])
    print("\nrows = your category, columns = the router's label\n" + table.to_string())
    wrong = s.index[~right.to_numpy()]
    if len(wrong):
        print("\nmisrouted: " + ", ".join(f"{df.at[i, 'id']} {df.at[i, 'category']}->{first[i] or '(error)'}" for i in wrong))
    if (~scored).any():
        print(f"\nunanswerable ({(~scored).sum()}, not scored) were routed to: "
              + ", ".join(f"{k} {v}" for k, v in first[~scored].value_counts().items()))
    if len(preds) > 1:
        flips = sum(int((p != first).sum()) for p in preds[1:])
        print(f"\nflips: {flips} label changes across {len(preds)} passes at temperature {TEMPERATURE}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="local Ollama model (default: llm_model in config.yaml, which would run the router)")
    ap.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    ap.add_argument("--confirm-holdout", action="store_true", help="required for --split holdout or all")
    ap.add_argument("--repeat", type=int, default=1, help="passes over the questions, to count label flips (default 1)")
    args = ap.parse_args()
    # KB:DECISION (§7 rules) the holdout stays unseen until the end; a router tuned on dev is checked there once.
    if args.split != "dev" and not args.confirm_holdout:
        sys.exit("The holdout is checked once, at the end. Add --confirm-holdout if this is that run.")

    cfg = load_config()
    model = args.model or cfg["llm_model"]
    path = cfg["questions_file"].with_name("questions_clean.csv")
    if not path.exists():
        sys.exit(f"{path.name} not found next to the questions file. Run prep_questions first.")
    q_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    q = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if args.split != "all":
        q = q[q["split"] == args.split]
    q = q.reset_index(drop=True)
    if q.empty:
        sys.exit(f"no questions in split {args.split!r}")
    unknown = sorted(set(q["category"]) - set(LABELS) - {UNANSWERABLE})
    if unknown:
        print(f"WARNING: categories the router cannot return, scored as misses: {', '.join(unknown)}", file=sys.stderr)

    client = ollama.Client(timeout=120)
    ensure_local(client, model)
    unload_others(client, model)   # the judge (~8 GB) may still be resident
    print(f"routing {len(q)} {args.split} questions ({path.name}, sha256 {q_hash}) with {model}, prompt {PROMPT_SHA}"
          + (f", {args.repeat} passes" if args.repeat > 1 else ""))
    state = {"think_arg": True}
    preds, seconds = [], []
    for n in range(args.repeat):
        labels = []
        for r in q.itertuples():
            t = time.perf_counter()
            labels.append(route(client, model, r.question, state))
            seconds.append(time.perf_counter() - t)
        preds.append(pd.Series(labels, index=q.index))
        print(f"  pass {n + 1}: done")
    print(f"mean {sum(seconds) / len(seconds):.1f} s per question (the first includes loading the model)")
    report(q, preds)

    # KB:PRIVACY ids, categories and labels only: safe in the repo, like eval/per_question.
    ROUTING_DIR.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%dT%H%M%S")
    out = q[["id", "category", "split"]].copy()
    for n, p in enumerate(preds, 1):
        out[f"routed_{n}"] = p
    out = out.assign(model=model, prompt_sha=PROMPT_SHA, questions_sha=q_hash)
    dest = ROUTING_DIR / f"{stamp}_{slug(model)}.csv"
    out.to_csv(dest, index=False)
    print(f"\nlabels saved to {dest}")


if __name__ == "__main__":
    main()
