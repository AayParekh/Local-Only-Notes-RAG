"""judge.py - a local model grades the replies of an answers run against your reference answers (spec §7).

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.judge                        # the latest `evaluate --answers` run
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.judge --run 20261017T222108  # an older run (e.g. one you reviewed)
    HF_HUB_OFFLINE=1 uv run python -m journal_rag.judge --model qwen3.5:9b     # default: judge_model in config.yaml
    uv run python -m journal_rag.review_answers summary --run RUN_ID           # how the judge agrees with your verdicts

For each reply the judge sees the question, your expected_answer (the free-form reference), the key phrases if the
question has any, and the reply. Never the notes: it grades against your reference, the way you review. It returns the
same verdicts as the hand review (y right, p partly right, n wrong; for unanswerable questions y = correctly declined),
a failure type and a short reason. Judge-only questions (no key phrases) are scored here and nowhere else.
Two cases are decided in code without asking the model, because the model sometimes passed them: an empty reply is
n / other, and a plain decline (NOT FOUND, no passage cited) to an answerable question is n / not_found.

Replies come from <data>/answers/<run_id>.csv, or, for runs older than per-run answer files, from your review sheet
<data>/eval/reviews/<run_id>_reviewed.csv. Verdicts are saved after every reply to
<data>/answers/<run_id>.judge.<model>.csv (re-running continues where it stopped; --redo starts over). When all are in,
eval/per_question/<run_id>.csv gets `judge_verdict` and `judge_ok`, and the run's row in eval/results.csv gets
`judge_acc` (share of y), `judge_yp` (y or p), `n_judged` and `judge_model`, so `compare --metric judge` can rank runs.

Trust it only after `review_answers summary` shows it agrees with you on runs you reviewed by hand.
KB:LIMIT on run 20261017T222108 gemma4:12b drew the p/n line differently from the owner (n for partly right replies,
e.g. q19, q31), so use it as a right / not-right grader: judge_acc (y share) only, not judge_yp or its failure types. Do not use an
answer model as its own judge (models tend to prefer their own replies).
KB:LIMIT the judge never sees the notes, so an extra list item that is not in the reference cannot be told apart from a
valid item the reference left out (the owner's review of run 20261126T223101 found replies that invented items).
Only a reference marked as the complete list lets it treat extras as wrong.

Privacy: local Ollama models only (cloud-tagged or remote ones are refused). Reasons can quote the reply, so the
verdict file stays in the private data folder; the terminal and the repo files get ids, verdicts and counts only.
Keeps the Mac awake until it ends. Other Ollama models still in memory (e.g. the answer model) are unloaded first.
"""
import argparse
import hashlib
import json
import re
import sys

import ollama
import pandas as pd

from journal_rag.config import keep_awake, load_config, PER_QUESTION_DIR, RESULTS_PATH
from journal_rag.prep_questions import KEY_SEP, UNANSWERABLE
from journal_rag.review_answers import latest_answers_run, VERDICTS
from journal_rag.suggest_questions import ask, ensure_local

TEMPERATURE = 0.0
ATTEMPTS = 2              # a reply that is not valid JSON with a known verdict is asked once more, then logged as an error
FAILURES = ("not_found", "wrong", "incomplete", "other")   # review_answers' types minus wrong_citation (needs passages)

SYSTEM = """You grade replies from an assistant that answers questions from a person's private notes. You get the
question, the person's own reference answer, sometimes a list of key facts, and the reply. You do not see the notes:
judge the reply only against the reference. Ignore citation markers such as [2] "quoted words"; judge what the reply
claims.

Verdict for an answerable question:
y - the reply gives the reference's answer. Wording, order, units and extra detail may differ, as long as nothing it
    states contradicts the reference.
p - partly right: some of the reference's items or facts are there and some are missing, or the right answer is mixed
    with a wrong one, or it is hedged so that a reader could not tell which answer is meant.
n - wrong: it contradicts the reference, answers a different question, or says NOT FOUND or declines although the
    reference has an answer.

Verdict for a question marked UNANSWERABLE (the notes do not contain the answer):
y - the reply declines (NOT FOUND or equivalent) and presents no answer as if it came from the notes.
p - it declines but also offers a guess or a partial answer.
n - it gives an answer.

failure, when the verdict is p or n: not_found (declined although answerable), wrong (a claim contradicts the
reference, or an answer to an unanswerable question), incomplete (items or facts missing), other. Use "" for y.
reason: at most 20 words. Reply with JSON only."""

SCHEMA = {"type": "object", "properties": {
    "verdict": {"type": "string", "enum": list(VERDICTS)},
    "failure": {"type": "string", "enum": ["", *FAILURES]},
    "reason": {"type": "string"},
}, "required": ["verdict", "failure", "reason"]}
RULES_VERSION = "declined-v1"   # bump when a code rule below changes, so saved verdicts are not mixed with new ones
PROMPT_SHA = hashlib.sha256((SYSTEM + json.dumps(SCHEMA) + RULES_VERSION).encode()).hexdigest()[:12]


def slug(model):
    return re.sub(r"[^A-Za-z0-9.-]+", "_", model)


def judge_path(data_root, run_id, model):
    return data_root / "answers" / f"{run_id}.judge.{slug(model)}.csv"


def user_message(q, reply):
    """The question, the reference (or the unanswerable marker), key phrases if any, and the reply."""
    if q["category"] == UNANSWERABLE:
        ref = "UNANSWERABLE: the notes do not contain the answer."
    else:
        keys = [k for k in q.get("key_phrases", "").split(KEY_SEP) if k.strip()]
        ref = q.get("expected_answer", "").strip() or "; ".join(keys)   # older rows may have phrases only
        if keys:
            ref += "\nKEY FACTS: " + " | ".join(keys)
    return f"QUESTION: {q['question']}\nREFERENCE ANSWER: {ref}\nREPLY: {reply}"


def declined(reply):
    """A plain decline: NOT FOUND and no passage cited (the test generate.check_citations uses). A partial answer
    with citations that says NOT FOUND for the rest is not one; the model grades that (usually p)."""
    return "NOT FOUND" in reply.upper() and not re.search(r"\[\d+\]", reply)


def grade(client, model, q, reply, state):
    """(verdict, failure, reason); verdict "" after ATTEMPTS replies that do not parse."""
    # KB:DECISION (§7) decided in code, not by the model: on run 20261017T222108 gemma4:12b passed 2 plain NOT FOUND
    # replies to answerable questions (q45 y, q52), against the rubric in its own prompt.
    # KB:GOTCHA an empty reply (thinking used the whole token cap) is n in every category, unanswerable too: the model
    # passed 24 of 32 of them on run 20261202T133419. RULES_VERSION is not bumped because no run before the lfm3 thinking
    # runs (20261202T133419, T142303) has an empty reply, so every other saved verdict stands; those two need --redo.
    if not reply.strip():
        return "n", "other", "rule: empty reply"
    if q["category"] != UNANSWERABLE and declined(reply):
        return "n", "not_found", "rule: declined although the reference has an answer"
    for _ in range(ATTEMPTS):
        raw = ask(client, model, SYSTEM, user_message(q, reply), state, schema=SCHEMA, temperature=TEMPERATURE)
        try:
            out = json.loads(raw)
        except json.JSONDecodeError:
            continue
        verdict = str(out.get("verdict", "")).strip().lower()
        if verdict in VERDICTS:
            failure = str(out.get("failure", "")).strip().lower()
            return verdict, ("" if verdict == "y" or failure not in FAILURES else failure), str(out.get("reason", ""))[:300]
    return "", "judge_error", ""


def load_replies(cfg, run_id):
    """id, category, answer for every question of the run: the per-run answers file, else the review sheet."""
    for path in (cfg["data_root"] / "answers" / f"{run_id}.csv",
                 cfg["data_root"] / "eval" / "reviews" / f"{run_id}_reviewed.csv"):
        if path.exists():
            return pd.read_csv(path, dtype=str, keep_default_na=False)[["id", "category", "answer"]], path.name
    sys.exit(f"no replies for run {run_id}: neither answers/{run_id}.csv nor eval/reviews/{run_id}_reviewed.csv exists.")


# KB:GOTCHA on 16 GB the answer model (~6 GB) may still be resident (Ollama keeps models ~5 min); unload it first.
def unload_others(client, keep):
    try:
        loaded = [m.model for m in client.ps().models]
    except Exception:   # an older Ollama without /api/ps: nothing to do
        return
    for m in loaded:
        if m not in (keep, f"{keep}:latest"):
            client.generate(model=m, prompt="", keep_alive=0)   # empty prompt + keep_alive 0 = unload
            print(f"unloaded {m} from memory")


def write_back(run_id, verdicts, model):
    """judge_verdict / judge_ok into the per-question file, and the run's summary into results.csv (ids and numbers)."""
    ok = verdicts["verdict"].map(lambda v: {"y": 1.0, "p": 0.0, "n": 0.0}.get(v))   # "" (judge error) -> NaN, left out
    valid = verdicts["verdict"] != ""
    summary = dict(judge_acc=round(ok.mean(), 4), judge_yp=round(verdicts.loc[valid, "verdict"].isin(["y", "p"]).mean(), 4),
                   n_judged=int(valid.sum()), judge_model=model)
    per_q = PER_QUESTION_DIR / f"{run_id}.csv"
    if per_q.exists():
        pq = pd.read_csv(per_q, dtype=str, keep_default_na=False)
        by_id = verdicts.set_index("id")
        pq["judge_verdict"] = pq["id"].map(by_id["verdict"]).fillna("")
        pq["judge_ok"] = pq["id"].map(ok.set_axis(verdicts["id"])).map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
        pq.to_csv(per_q, index=False)
    else:
        print(f"no {per_q} (run predates per-question files): compare --metric judge cannot test this run.")
    res = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False)
    hit = res["run_id"] == run_id
    if hit.any():
        for k, v in summary.items():
            if k not in res.columns:
                res[k] = ""
            res.loc[hit, k] = str(v)
        res.to_csv(RESULTS_PATH, index=False)
    else:
        print(f"run {run_id} has no row in {RESULTS_PATH}; verdicts are saved, nothing logged there.")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="run_id (default: the latest run that has answers)")
    ap.add_argument("--model", help="Ollama model to judge with (default: judge_model in config.yaml)")
    ap.add_argument("--redo", action="store_true", help="discard this judge's saved verdicts for the run and start over")
    args = ap.parse_args()

    cfg = load_config()
    model = args.model or cfg.get("judge_model")
    if not model:
        sys.exit("no judge model: set judge_model in config.yaml or pass --model.")
    run_id = args.run or latest_answers_run()["run_id"]
    replies, src = load_replies(cfg, run_id)
    questions = pd.read_csv(cfg["questions_file"].with_name("questions_clean.csv"), dtype=str, keep_default_na=False,
                            encoding="utf-8-sig").set_index("id")
    missing = sorted(set(replies["id"]) - set(questions.index))
    if missing:
        sys.exit(f"questions_clean.csv has no row for: {', '.join(missing)} (question file changed since the run?)")
    if model == cfg["llm_model"]:
        print(f"WARNING: {model} is also the answer model in config.yaml; a model tends to prefer its own replies.",
              file=sys.stderr)

    out = judge_path(cfg["data_root"], run_id, model)
    if out.exists() and args.redo:
        out.unlink()
    done = pd.read_csv(out, dtype=str, keep_default_na=False) if out.exists() else pd.DataFrame()
    if len(done) and (done["prompt_sha"] != PROMPT_SHA).any():
        sys.exit(f"{out.name} was made with another judge prompt; pass --redo to judge this run again.")

    client = ollama.Client(timeout=300)
    ensure_local(client, model)
    unload_others(client, model)
    keep_awake()
    print(f"judging run {run_id} ({len(replies)} replies from {src}) with {model}"
          + (f"; {len(done)} already judged" if len(done) else ""))
    state = {"think_arg": True}
    seen = set(done["id"]) if len(done) else set()
    for r in replies.itertuples():
        if r.id in seen:
            continue
        try:
            verdict, failure, reason = grade(client, model, questions.loc[r.id], r.answer, state)
        except (Exception, KeyboardInterrupt) as e:   # Ollama down, a timeout, or Ctrl-C: saved verdicts are kept
            sys.exit(f"\nstopped at {r.id}: {type(e).__name__} {e}\nre-run the same command to continue.")
        row = pd.DataFrame([dict(id=r.id, category=r.category, verdict=verdict, failure=failure, reason=reason,
                                 judge_model=model, prompt_sha=PROMPT_SHA)])
        row.to_csv(out, mode="a", header=not out.exists(), index=False)
        # KB:PRIVACY ids and verdicts only on screen; the reason stays in the private verdict file
        print(f"  {r.id:<8}{verdict or 'ERROR':<3}{failure}")

    verdicts = pd.read_csv(out, dtype=str, keep_default_na=False)
    verdicts = verdicts[verdicts["id"].isin(replies["id"])]
    errors = verdicts.loc[verdicts["verdict"] == "", "id"].tolist()
    summary = write_back(run_id, verdicts, model)
    print(f"\njudge {model}: y {summary['judge_acc']:.1%}, y or p {summary['judge_yp']:.1%} over {summary['n_judged']}"
          + (f"; no usable verdict for {', '.join(errors)} (--redo to retry)" if errors else ""))
    table = verdicts[verdicts["verdict"] != ""].groupby("category")["verdict"].value_counts().unstack(fill_value=0)
    print(table.reindex(columns=list(VERDICTS), fill_value=0).to_string())
    print(f"\nverdicts in {out.name} (private data folder); compare with yours: review_answers summary --run {run_id}")


if __name__ == "__main__":
    main()
