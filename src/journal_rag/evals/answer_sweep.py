"""answer_sweep.py - stage 4 (spec §7): answer runs over answer models x chunk size x k_final, each judged as it ends.

    uv run python -m journal_rag.evals.answer_sweep --dry-run      # what is done, half done, or still to run
    uv run python -m journal_rag.evals.answer_sweep                # run (or continue) the stage-4 grid
    uv run python -m journal_rag.evals.answer_sweep --models qwen3.5:9b --cells 150:10,250:6
    uv run python -m journal_rag.evals.answer_sweep --models lfm3:1.7b --cells 150:10 --set think=true

The default grid is stage 4's: answer models qwen3.5:4b, qwen3.5:9b, gemma4:e4b, and cells (chunk_tokens:k_final)
150:10, 150:20, 250:6, 250:12, i.e. ~1,200 and ~2,400 tokens of context at each chunk size. Every other setting comes
from config.yaml. Each run is `evaluate --answers` on the dev split, then `judge.py` on that run.

Re-running is safe and continues where it stopped. For each cell, against the current questions_clean.csv:
    done           an answered run with judge_acc from judge_model is in eval/results.csv: skipped
    not judged     an answered run without judge_acc: only judge.py runs
    stopped        a partial answer run with the same settings is saved: evaluate --resume continues it
    to run         otherwise: evaluate --answers, then judge.py
A failed step is reported and the sweep goes on to the next cell (exit 1 at the end). Ctrl-C stops the whole sweep;
evaluate keeps the replies saved so far, and running the sweep again resumes that run.

Before each answer run, every model still loaded in Ollama is unloaded (the judge would otherwise sit next to the
answer model on 16 GB). Keeps the Mac from idle-sleeping (closing the lid still sleeps it). evaluate and judge print
ids, verdicts and scores only; this script prints settings and scores. Compare the runs with
`compare --metric judge`.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import ollama
import pandas as pd

from journal_rag.config import (
    apply_overrides,
    git_commit,
    keep_awake,
    load_config,
    LOGGED_KEYS,
    OLD_ROW_DEFAULTS,
    RESULTS_PATH,
)
from journal_rag.core.llm import unload_others

# KB:SPEC (§7 stage 4) answer-model candidates and cells (chunk_tokens:k_final): budgets ~1,200 / ~2,400 tokens.
MODELS = ["qwen3.5:4b", "qwen3.5:9b", "gemma4:e4b"]
CELLS = ["150:10", "150:20", "250:6", "250:12"]
SPLIT, KINDS = "dev", "all"   # never the holdout; all kinds, as stage 4 is defined


def parse_cells(text):
    cells = []
    for c in text.split(","):
        size, sep, k = c.strip().partition(":")
        if not sep or not size.isdigit() or not k.isdigit():
            sys.exit(f"--cells {c!r}: expected chunk_tokens:k_final, e.g. 150:10")
        cells.append((int(size), int(k)))
    return cells


def same(a, b):
    """Two logged values are equal, whatever the type they were written with ("150" / 150 / 150.0, "True" / True)."""
    a, b = str(a).strip(), str(b).strip()
    try:
        return float(a) == float(b)
    except ValueError:
        return a.lower() == b.lower()


def cell_cfg(cfg, model, size, k):
    c = dict(cfg)
    apply_overrides(c, [f"llm_model={model}", f"chunk_tokens={size}", f"k_final={k}"])
    return c


def matches(rec, ccfg, q_hash, split=SPLIT):
    """A results row or a partial run's signature that was made with exactly these settings and question file."""
    # rows and signatures written before a key was logged get its old value, as in compare.py
    return (all(same(rec.get(k) or OLD_ROW_DEFAULTS.get(k, ""), ccfg[k]) for k in LOGGED_KEYS)
            and same(rec.get("questions_sha", ""), q_hash) and same(rec.get("split", ""), split)
            and same(rec.get("kinds", KINDS) or KINDS, KINDS))


def answered_runs(ccfg, q_hash, split=SPLIT):
    """Rows of results.csv for answer runs of this cell on the current question file, oldest first."""
    if not RESULTS_PATH.exists():
        return pd.DataFrame()
    res = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False)
    if "n_answers" not in res.columns:
        return pd.DataFrame()
    res = res[res["n_answers"] != ""]
    return res[[matches(r, ccfg, q_hash, split) for r in res.to_dict("records")]]


def stopped_run(cfg, ccfg, q_hash, split=SPLIT):
    """run_id of a saved partial answer run with these settings, or None. The .json holds settings only, no text."""
    for sig in sorted((cfg["data_root"] / "answers").glob("*.partial.json")):
        if matches(json.loads(sig.read_text()), ccfg, q_hash, split):
            return sig.name.removesuffix(".partial.json")
    return None


def status(cfg, ccfg, q_hash):
    """(state, run_id): done / not judged / stopped / to run."""
    runs = answered_runs(ccfg, q_hash)
    judged = [r for r in runs.to_dict("records")
              if r.get("judge_acc", "") != "" and r.get("judge_model", "") == cfg["judge_model"]]
    if judged:
        return "done", judged[-1]["run_id"]
    if len(runs):
        return "not judged", runs.iloc[-1]["run_id"]
    partial = stopped_run(cfg, ccfg, q_hash)
    return ("stopped", partial) if partial else ("to run", None)


STOPPED = "\nstopped (Ctrl-C). Run the sweep again to continue; a stopped answer run is resumed."


def run(cmd, env):
    """Runs a step with its output on screen (ids and scores only). Ctrl-C stops the sweep, not just the step."""
    # KB:GOTCHA Ctrl-C reaches the child too. subprocess.run would kill it 0.25 s later; waiting lets evaluate and
    # judge finish their own Ctrl-C handling (both keep every reply / verdict saved so far).
    proc = subprocess.Popen(cmd, env=env)
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        sys.exit(STOPPED)
    if code in (-2, 130):
        sys.exit(STOPPED)
    return code == 0


def label(model, size, k):
    return f"{model:<12} {size} tokens  k_final {k:<3}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS), help=f"answer models (default: {','.join(MODELS)})")
    ap.add_argument("--cells", default=",".join(CELLS), help=f"chunk_tokens:k_final pairs (default: {','.join(CELLS)})")
    ap.add_argument("--dry-run", action="store_true", help="show each run's state without running anything")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config.yaml key for every run (e.g. think=true); repeatable")
    args = ap.parse_args()

    cfg = load_config()
    # KB:DECISION overrides go into cfg before the done / stopped checks, so a run is matched on them too
    apply_overrides(cfg, args.set)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    # KB:DECISION (§7) the judge must not be one of the answer models it grades (self-preference)
    if cfg["judge_model"] in models:
        sys.exit(f"{cfg['judge_model']} is judge_model in config.yaml; it cannot also be an answer model here.")
    clean = cfg["questions_file"].with_name("questions_clean.csv")
    q_hash = hashlib.sha256(clean.read_bytes()).hexdigest()[:12]   # the hash evaluate logs
    plan = [(m, size, k) for m in models for size, k in parse_cells(args.cells)]
    states = [status(cfg, cell_cfg(cfg, *p), q_hash) for p in plan]
    print(f"stage 4: {len(plan)} runs on {clean.name} ({q_hash}), split {SPLIT}, judge {cfg['judge_model']}")
    for p, (state, run_id) in zip(plan, states):
        print(f"  {label(*p)}  {state}" + (f" ({run_id})" if run_id else ""))
    if args.dry_run:
        return

    if git_commit().endswith("+dirty"):
        print("WARNING: tracked files differ from the last commit; these rows will log '+dirty'.", file=sys.stderr)
    keep_awake()
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    client = ollama.Client(timeout=60)
    py = [sys.executable, "-m"]
    failed = []
    for n, ((model, size, k), (state, run_id)) in enumerate(zip(plan, states), 1):
        head = f"\n[{n}/{len(plan)}] {label(model, size, k)}"
        if state == "done":
            continue
        ccfg = cell_cfg(cfg, model, size, k)
        if state in ("to run", "stopped"):
            print(f"{head}: {'resuming ' + run_id if run_id else 'answering'} ...", flush=True)
            unload_others(client, model)   # KB:GOTCHA the judge (~8 GB) may still be loaded from the previous run
            t0 = time.perf_counter()
            cmd = py + ["journal_rag.evals.evaluate", "--answers", "--split", SPLIT, "--set", f"llm_model={model}",
                        "--set", f"chunk_tokens={size}", "--set", f"k_final={k}"]
            for pair in args.set:
                cmd += ["--set", pair]
            if not run(cmd + (["--resume", run_id] if run_id else []), env):
                failed.append(f"{label(model, size, k)} (evaluate)")
                continue
            runs = answered_runs(ccfg, q_hash)
            if not len(runs):
                failed.append(f"{label(model, size, k)} (no results row after evaluate)")
                continue
            run_id = runs.iloc[-1]["run_id"]
            print(f"  answered in {(time.perf_counter() - t0) / 60:.0f} min: run {run_id}")
        print(f"{head}: judging run {run_id} ...", flush=True)
        if not run(py + ["journal_rag.evals.judge", "--run", run_id], env):
            failed.append(f"{label(model, size, k)} (judge, run {run_id})")

    print("\nSTAGE 4 RUNS (phrase score and judge_acc; rank them with compare --metric judge)")
    for p in plan:
        runs = answered_runs(cell_cfg(cfg, *p), q_hash)
        r = runs.iloc[-1] if len(runs) else None
        acc = (lambda c: f"{float(r[c]):6.1%}" if r is not None and r.get(c, "") != "" else "     -")
        print(f"  {label(*p)}  phrase {acc('answer_acc')}  judge {acc('judge_acc')}"
              + (f"  ({r['run_id']})" if r is not None else "  (no run)"))
    if failed:
        print("failed: " + "; ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
