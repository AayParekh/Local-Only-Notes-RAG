"""failures.py - one CSV of the dev questions that fail most often across judged answer runs, to look for patterns.

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.failures

Runs counted: dev answer runs of config.yaml's llm_model, thinking off, graded by judge_model, on the same question
file as the latest such run. A fail is any judge verdict other than y (p or n).

Writes <data>/eval/failures.csv, most failures first. `my_pattern` is for your own labels and is kept on a re-run.
`failed_reply` and `judge_reason` come from the most recent run the question failed; the retrieval columns come from
the latest run. recall5 is the share of answer notes in the top 5; ctx_all is 1 when every key phrase was in the top
k_final chunks (blank without phrases; list-routed questions are sent the whole top note instead, so read it with care).

Privacy: the file holds question and reply text, so it stays in the private data folder; the terminal gets counts only.
"""
import pandas as pd

from journal_rag.config import load_config, PER_QUESTION_DIR, RESULTS_PATH
from journal_rag.evals.judge import judge_path

MINE = "my_pattern"


def counted_runs(cfg):
    """run_ids to count, oldest first. KB:DECISION dev only: built for the stage-5 failure analysis, before the holdout (§7 stage 7) was read."""
    res = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False)
    res = res[(res["split"] == "dev") & (res["llm_model"] == cfg["llm_model"]) & (res["think"] != "True")
              & (res["judge_model"] == cfg["judge_model"])]
    res = res[[(PER_QUESTION_DIR / f"{r}.csv").exists() for r in res["run_id"]]]
    if res.empty:
        raise SystemExit(f"no judged dev runs of {cfg['llm_model']} graded by {cfg['judge_model']}.")
    res = res.sort_values("timestamp")
    return res.loc[res["questions_sha"] == res["questions_sha"].iloc[-1], "run_id"].tolist()


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def main():
    cfg = load_config()
    runs = counted_runs(cfg)
    scores = pd.concat([read(PER_QUESTION_DIR / f"{r}.csv").assign(run_id=r) for r in runs])
    scores = scores[scores["judge_verdict"] != ""]
    questions = read(cfg["questions_file"].with_name("questions_clean.csv")).set_index("id")

    rows = []
    for qid, s in scores.groupby("id", sort=False):
        failed = s[s["judge_verdict"] != "y"]
        if failed.empty or qid not in questions.index:
            continue
        q, last, last_failed = questions.loc[qid], s.iloc[-1], failed["run_id"].iloc[-1]
        replies = read(cfg["data_root"] / "answers" / f"{last_failed}.csv").set_index("id")
        verdicts = read(judge_path(cfg["data_root"], last_failed, cfg["judge_model"])).set_index("id")
        rows.append({
            "id": qid, "category": q["category"], "source": q.get("source", ""),
            "fails": len(failed), "runs": len(s), "fail_share": round(len(failed) / len(s), 2),
            "latest_verdict": last["judge_verdict"], "recall5": last["recall5"], "ctx_all": last["ctx_all"],
            "route": last.get("route", ""), "question": q["question"],
            "expected_answer": q.get("expected_answer", ""), "key_phrases": q.get("key_phrases", ""),
            "failed_reply": replies["answer"].get(qid, ""), "judge_reason": verdicts["reason"].get(qid, ""),
        })
    table = pd.DataFrame(rows).sort_values(["fail_share", "fails", "category", "id"],
                                           ascending=[False, False, True, True])

    out = cfg["data_root"] / "eval" / "failures.csv"
    old = read(out).set_index("id")[MINE] if out.exists() else pd.Series(dtype=str)
    table.insert(1, MINE, table["id"].map(old).fillna(""))
    table.to_csv(out, index=False, encoding="utf-8-sig")

    every = table[table["fails"] == table["runs"]]
    print(f"{len(runs)} runs counted ({runs[0]} to {runs[-1]})")
    print(f"{len(table)} questions failed at least once; {len(every)} failed every run they were judged in")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
