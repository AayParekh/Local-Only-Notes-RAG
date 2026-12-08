"""inspect_log.py - turn an answers run into an Inspect log, so you can read the replies in Inspect's viewer (spec §7).

    uv run python -m journal_rag.evals.inspect_log --blind --sample 25        # blind review: 25 random replies, no verdicts
    uv run python -m journal_rag.evals.inspect_log                            # latest answers run, every reply, all verdicts
    uv run python -m journal_rag.evals.inspect_log --run 20261126T223101 --ids q3,q17
    uv run python -m journal_rag.evals.inspect_log --run 20261126T223101 --disagree   # judge-check rows: you vs judge on y
    uv run inspect view --log-dir ~/Documents/journal-data/inspect_logs    # then open http://127.0.0.1:7575

Nothing is generated or judged here. The replies come from <data>/answers/<run_id>.csv (`evaluate --answers`), the
judge's verdicts from judge.py's file for `judge_model` in config.yaml, and yours from the review sheet
(<data>/eval/reviews/<run_id>_reviewed.csv). The sample list has these columns and no others:
    Id, Input (the question), Target (your reference answer), Answer (the reply), and
    My verdict      your y/p/n from the review sheet; none = not reviewed
    Judge verdict   y/p/n from judge.py. Only verdicts made with judge.py's current prompt are shown (the validated
                    one, spec §7); a file made with another prompt is refused.
    Phrase verdict  right = every key phrase present (unanswerable: said NOT FOUND), wrong = not; none = judge-only
    Judge reason    the judge's reason, cut to the first ~15 characters by the viewer's column width; the whole
                    reason is on the sample page (Scoring tab, explanation). The terminal prints the share right (y) for each,
as judge_acc counts it. Record your own verdicts in the review sheet (`review_answers init`), not here. Rebuilding
replaces the older log of the same run and kind.

--blind leaves the three verdict columns and the judge's reason out, so you can review before seeing any. --sample N picks N replies at random (--seed, default 0, so the same N gives
the same ids) and prints their ids; build the full log after your review.

Privacy: the log holds question, reference and reply text, so it goes to <data>/inspect_logs (the private folder);
the terminal gets ids and counts only. The viewer serves on 127.0.0.1 and its page may only connect back to it.
"""
import argparse
import os
import random
import sys

from inspect_ai import eval as inspect_eval
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Score, scorer
from inspect_ai.solver import solver
from inspect_ai.viewer import TaskSamplesColumn, TaskSamplesView, ViewerConfig
import pandas as pd

from journal_rag.config import load_config, RESULTS_PATH
from journal_rag.evals.judge import judge_path, PROMPT_SHA
from journal_rag.evals.prep_questions import UNANSWERABLE
from journal_rag.evals.review_answers import latest_answers_run, VERDICTS
from journal_rag.evals.scoring import split_phrases

VERDICT_COLUMNS = {"mine": "My verdict", "judge": "Judge verdict", "phrase": "Phrase verdict"}   # key: column header
# KB:LIMIT the viewer caps a score column at 120 px without wrapping, so this column shows ~15 characters of the reason;
# the whole reason is on the sample page (Scoring tab). Input/Target/Answer are the only wide columns.
LIST_COLUMNS = {**VERDICT_COLUMNS, "reason": "Judge reason"}
NONE = "none"   # not "-": the viewer renders score values as markdown, and "-" becomes a bullet
# KB:GOTCHA run metadata shown in the viewer's header; values come from the run's row in results.csv when it has one.
RUN_KEYS = ["llm_model", "prompt_version", "chunk_tokens", "k_final", "embed_model", "search_method", "rerank_on", "split", "commit"]


# KB:GOTCHA the viewer's sample list fills its Answer column from a score's `answer`, and a replayed reply has no model
# event for the Transcript tab, so every score carries the reply as `answer`.
# KB:DECISION one score whose value is a dict, so the list shows mine | judge | phrase as columns side by side. The
# judge's reason stays out of the list (sample page, Scoring tab: explanation); the list is exactly the owner's choice
# of columns, set by sample_list() below (tested in inspect-ai 0.3.292).
@scorer(metrics=[], name="verdicts")
def verdicts(table):
    async def score(state, target):
        row = table[state.sample_id]
        return Score(value={c: row[c] for c in LIST_COLUMNS}, answer=state.output.completion,
                     explanation=row["explanation"] or None)
    return score


@scorer(metrics=[], name="reply")
def reply_only():
    """Blind logs: no verdicts. The value is the category, so the list still has a score (and the Answer column)."""
    async def score(state, target):
        return Score(value={"category": state.metadata["category"]}, answer=state.output.completion,
                     explanation="blind review: no verdicts in this log")
    return score


# KB:DECISION the sample list shows exactly: id, question, reference, reply, then my / judge / phrase verdict and judge
# reason (none of those for --blind). The viewer applies this only where you have not changed the columns in that
# browser (yours win).
def sample_list(blind):
    # KB:GOTCHA columns a view leaves out fall back to the viewer's own defaults (status, tokens, duration show up again),
    # so every built-in column is listed, the unwanted ones as hidden.
    base = [TaskSamplesColumn(id=c) for c in ("sampleId", "input", "target", "answer")]
    hidden = [TaskSamplesColumn(id=c, visible=False) for c in
              ("sampleStatus", "sampleUuid", "epoch", "tokens", "duration", "retries", "error", "limit")]
    scores = ([TaskSamplesColumn.score("reply", "category", visible=False)] if blind
              else [TaskSamplesColumn.score("verdicts", k) for k in LIST_COLUMNS])
    return ViewerConfig(task_samples_view=TaskSamplesView(
        name="review", columns=base + scores + hidden, multiline=True, score_labels=dict(LIST_COLUMNS)))


@solver
def replay(replies, model_name):
    """Puts the saved reply in as the model's output; no model is called."""
    async def solve(state, generate):
        state.output = ModelOutput.from_content(model=model_name, content=replies[state.sample_id])
        state.messages.append(state.output.message)
        return state
    return solve


def reference(q):
    """The target the viewer shows: your expected_answer, else the key phrases (older rows), with the key phrases."""
    if q["category"] == UNANSWERABLE:
        return "UNANSWERABLE: the reply should decline (NOT FOUND)."
    keys = split_phrases(q.get("key_phrases", ""))
    ref = q.get("expected_answer", "").strip() or "; ".join(keys)
    return ref + (f"\nKEY FACTS: {' | '.join(keys)}" if keys and q.get("expected_answer", "").strip() else "")


def load_answers(cfg, run_id):
    """The run's replies with evaluate's flags; for runs older than per-run files, the review sheet's replies."""
    path = cfg["data_root"] / "answers" / f"{run_id}.csv"
    if path.exists():
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    sheet = cfg["data_root"] / "eval" / "reviews" / f"{run_id}_reviewed.csv"
    if sheet.exists():
        return pd.read_csv(sheet, dtype=str, keep_default_na=False)[["id", "category", "answer"]]
    sys.exit(f"no replies for run {run_id}: neither answers/{run_id}.csv nor eval/reviews/{run_id}_reviewed.csv exists.")


def phrase_scores(answers):
    if "correct" not in answers.columns:
        return {}
    out = {}
    for r in answers.itertuples():
        if r.correct in ("True", "False"):
            ok = r.correct == "True"
            why = (("said NOT FOUND" if ok else "did not say NOT FOUND") if r.category == UNANSWERABLE
                   else ("every key phrase present" if ok else "a key phrase missing, or NOT FOUND"))
            out[r.id] = ("right" if ok else "wrong", why)
    return out


def judge_scores(cfg, run_id):
    """judge.py's verdicts for judge_model, only if every one was made with judge.py's current (validated) prompt."""
    model = cfg.get("judge_model")
    path = judge_path(cfg["data_root"], run_id, model) if model else None
    if not path or not path.exists():
        return None, f"not judged by {model} yet: run judge.py --run {run_id}"
    j = pd.read_csv(path, dtype=str, keep_default_na=False)
    # KB:DECISION (§7) only the validated judge is shown: same model as config judge_model and judge.py's current prompt
    # and code rules (PROMPT_SHA). A verdict file made with another prompt is refused, not shown next to valid ones.
    stale = j.loc[j["prompt_sha"] != PROMPT_SHA, "id"].tolist()
    if stale:
        sys.exit(f"{path.name}: {len(stale)} verdicts were made with another judge prompt than judge.py's current one "
                 f"({PROMPT_SHA}); re-judge with judge.py --run {run_id} --redo, or use --blind.")
    out = {r.id: (r.verdict, r.failure, r.reason) for r in j.itertuples() if r.verdict in VERDICTS}
    return out, (f"no verdict from {model}: not judged yet (judge.py --run {run_id} continues) "
                 f"or a judge error (--redo retries)")


def my_scores(cfg, run_id):
    path = cfg["data_root"] / "eval" / "reviews" / f"{run_id}_reviewed.csv"
    if not path.exists():
        return None
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for r in sheet.itertuples():
        v = r.verdict.strip().lower()
        if v in VERDICTS:
            out[r.id] = (v, getattr(r, "failure", "").strip(), getattr(r, "note", "").strip())
    return out


def run_row(run_id):
    if not RESULTS_PATH.exists():
        return {}
    res = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False)
    hit = res[res["run_id"] == run_id]
    return {k: hit.iloc[-1][k] for k in RUN_KEYS if k in hit.columns and hit.iloc[-1][k] != ""} if len(hit) else {}


def pick(ids, wanted, sample, seed):
    if wanted:
        unknown = sorted(set(wanted) - set(ids))
        if unknown:
            sys.exit(f"not in this run: {', '.join(unknown)}")
        return [i for i in ids if i in set(wanted)]
    if sample:
        chosen = set(random.Random(seed).sample(ids, min(sample, len(ids))))
        return [i for i in ids if i in chosen]
    return ids


def build_task(cfg, run_id, blind=False, ids=None, sample=None, seed=0, disagree=False):
    answers = load_answers(cfg, run_id)
    questions = pd.read_csv(cfg["questions_file"].with_name("questions_clean.csv"), dtype=str, keep_default_na=False,
                            encoding="utf-8-sig").set_index("id")
    missing = sorted(set(answers["id"]) - set(questions.index))
    if missing:
        sys.exit(f"questions_clean.csv has no row for: {', '.join(missing)} (question file changed since the run?)")
    judged, why_missing = judge_scores(cfg, run_id) if not blind else (None, "")
    mine = my_scores(cfg, run_id) if not blind else None
    if disagree:
        if blind or judged is None or mine is None:
            sys.exit("--disagree needs the judge's verdicts and your review sheet, and cannot be used with --blind.")
        # KB:DECISION right / not right only (y vs p or n), the line judge_acc and judge-check score on (spec §7)
        ids = [i for i in answers["id"] if i in judged and i in mine
               and (judged[i][0] == "y") != (mine[i][0] == "y")]
        if not ids:
            sys.exit("you and the judge agree on right / not right for every reply both of you graded.")
    keep = pick(answers["id"].tolist(), ids, sample, seed)
    answers = answers[answers["id"].isin(keep)]
    row = run_row(run_id)
    model_name = row.get("llm_model", "unknown model")
    flags = [c for c in ("split", "citations_ok", "truncated") if c in answers.columns]

    phrase = phrase_scores(answers) if not blind else {}
    notes = []
    if not blind and judged is None:
        notes.append(why_missing)
    if not blind and mine is None:
        notes.append("no review sheet: review_answers init")
    table, samples = {}, []
    for r in answers.to_dict("records"):
        q, i = questions.loc[r["id"]], r["id"]
        if not blind:
            jv, jf, jr = (judged or {}).get(i, (NONE, "", ""))
            mv, mf, mn = (mine or {}).get(i, (NONE, "", ""))
            pv, pwhy = phrase.get(i, (NONE, "judge-only question: no key phrases"))
            table[i] = {"mine": mv, "judge": jv, "phrase": pv, "reason": jr or NONE,
                        "explanation": "\n".join(x for x in (f"judge ({jv}{', ' + jf if jf else ''}): {jr}" if jr else "",
                                                              f"you: {mf}" if mf else "", f"your note: {mn}" if mn else "",
                                                              f"phrase: {pwhy}") if x)}
        samples.append(Sample(id=i, input=q["question"], target=reference(q),
                              metadata={"category": r["category"], **{c: r[c] for c in flags},
                                        **({"source": q["source"]} if "source" in q.index else {})}))
    scorers = [reply_only()] if blind else [verdicts(table)]

    kind = "blind" if blind else "disagree" if disagree else ""
    label = " · ".join(x for x in (model_name, row.get("chunk_tokens") and f"{row['chunk_tokens']} tok",
                                   row.get("k_final") and f"k {row['k_final']}", kind) if x)
    task = Task(dataset=samples, solver=replay(dict(zip(answers["id"], answers["answer"])), model_name),
                scorer=scorers, name=f"answers_{run_id}{f'_{kind}' if kind else ''}",
                display_name=f"{run_id} ({label})", metadata={"run_id": run_id, **row}, viewer=sample_list(blind))
    return task, answers["id"].tolist(), notes, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="run_id (default: the latest run that has answers)")
    ap.add_argument("--blind", action="store_true", help="leave out the phrase score, the judge and your verdicts")
    ap.add_argument("--ids", help="comma-separated question ids to include (default: all)")
    ap.add_argument("--sample", type=int, help="include N replies picked at random")
    ap.add_argument("--seed", type=int, default=0, help="seed for --sample (default 0)")
    ap.add_argument("--disagree", action="store_true",
                    help="only replies where you and the judge differ on right (y) vs not (p or n): the judge-check rows")
    args = ap.parse_args()

    cfg = load_config()
    run_id = args.run or latest_answers_run()["run_id"]
    ids = [i.strip() for i in args.ids.split(",") if i.strip()] if args.ids else None
    task, kept, notes, table = build_task(cfg, run_id, args.blind, ids, args.sample, args.seed, args.disagree)

    # KB:PRIVACY the log holds note-derived text, so it lives in the private data folder, never in the repo's ./logs.
    log_dir = cfg["data_root"] / "inspect_logs"
    log_dir.mkdir(exist_ok=True)
    # KB:DECISION one log per run and kind (full / blind / disagree): an older one is deleted, so the viewer never lists
    # an outdated copy next to the new one. Inspect writes task "answers_<run>_blind" as "..._answers-<run>-blind_<id>.eval".
    kind = "-blind" if args.blind else "-disagree" if args.disagree else ""
    old = list(log_dir.glob(f"*_answers-{run_id}{kind}_*.eval"))
    for f in old:
        f.unlink()
    # KB:PRIVACY log_realtime=False: otherwise Inspect buffers every sample (text included) in a database under
    # ~/Library/Application Support/inspect_ai/samplebuffer. ctl_server=False: no local control socket is needed.
    os.environ.setdefault("INSPECT_LOG_DIR", str(log_dir))
    log = inspect_eval(task, model="none", log_dir=str(log_dir), display="none", log_realtime=False, ctl_server=False,
                       score_display=False, log_level="warning")[0]
    if log.status != "success":
        sys.exit(f"inspect run failed: {log.status} {log.error.message if log.error else ''}")
    print(f"run {run_id}: {len(kept)} replies" + (" (blind: no verdicts)" if args.blind else ""))
    if args.sample or ids or args.disagree:
        print(f"ids: {', '.join(kept)}")
    for col in VERDICT_COLUMNS if table else ():
        vals = [row[col] for row in table.values() if row[col] != NONE]
        ok = sum(v in ("y", "right") for v in vals)
        print(f"  {col:<7}right {ok / len(vals):.1%} of {len(vals)}" if vals else f"  {col:<7}no verdicts")
    for n in notes:
        print(f"  {n}")
    print((f"replaced {len(old)} older log(s) of this kind\n" if old else "")
          + f"log: {log.location}\nview: uv run inspect view --log-dir {log_dir}")


if __name__ == "__main__":
    main()
