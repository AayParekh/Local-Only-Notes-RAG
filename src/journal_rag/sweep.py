"""sweep.py - run evaluate over a grid of settings (retrieval only, dev split).

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.sweep search_method=dense,bm25,hybrid bm25_stem=true,false
    uv run python -m journal_rag.sweep kinds=all,personal --dry-run      # just count the runs
    uv run python -m journal_rag.sweep embed_model=BAAI/bge-small-en-v1.5,BAAI/bge-base-en-v1.5   # downloads bge-base once

Each KEY=v1,v2 is a config.yaml key (or `kinds`: all, personal, quotes, or personal+quotes). The runs are the cross
product, one `python -m journal_rag.evaluate` process per combination, each appending a row to eval/results.csv.
Compare them with `python -m journal_rag.compare`.

Offline by default (HF_HUB_OFFLINE=1). The one exception is the first run of an embedding model (or, with
rerank_on=true, the reranker) that is not in the Hugging Face cache yet: that run goes online to download the model (model files only, no note text), and later runs
are offline again. Every embed_model must already have an entry in PREFIXES (embed.py), checked before anything runs.
Never touches the holdout, and never passes --answers: run those yourself on the top two or three configurations.
Prints settings, recall@5, MRR and context recall only (evaluate's own output is hidden unless a run fails).

A sweep does not re-chunk: a new chunk_tokens/overlap_tokens/header_on needs its chunks file from chunk.py first
(edit config.yaml and re-run chunk.py).
"""
import argparse
from itertools import product
import os
import subprocess
import sys
import time

import pandas as pd
import yaml

from journal_rag.config import git_commit, load_config, RERANK_MODEL, RESULTS_PATH

KINDS = "kinds"   # not a config key: evaluate takes it as --kinds, so it can be swept like one


# Turns the KEY=v1,v2 arguments into {key: [values]}. Values stay strings (they go back out as --set key=value).
# Exits on a key that is not in config.yaml, a key given twice, or an empty value list.
def parse_grid(items, cfg):
    grid = {}
    for item in items:
        key, sep, values = item.partition("=")
        vals = list(dict.fromkeys(v.strip() for v in values.split(",") if v.strip()))
        if not sep or not vals:
            sys.exit(f"{item!r}: expected KEY=v1,v2")
        if key not in cfg and key != KINDS:
            sys.exit(f"{key!r} is not a config.yaml key (or 'kinds')")
        if key in grid:
            sys.exit(f"{key!r} given twice")
        grid[key] = vals
    return grid


# Fails before any run starts if an embed_model has no PREFIXES entry, so a typo cannot waste half a sweep.
def check_prefixes(models):
    from journal_rag.embed import PREFIXES  # lazy: importing embed pulls in torch
    missing = [m for m in models if m not in PREFIXES]
    if missing:
        sys.exit(f"no PREFIXES entry in embed.py for: {', '.join(missing)} (query/document prefixes), add it first.")


# True if the model's config.json is already in the local Hugging Face cache, i.e. running it needs no download.
def model_cached(name):
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(name, "config.json"), str)


# Builds the evaluate command for one combination: always the dev split, `kinds` as --kinds (omitted for "all"),
# every other key as --set key=value. Never passes --answers or touches the holdout.
def evaluate_cmd(combo):
    cmd = [sys.executable, "-m", "journal_rag.evaluate", "--split", "dev"]
    for key, value in combo.items():
        if key == KINDS:
            if value != "all":
                cmd += ["--kinds", *value.split("+")]
        else:
            cmd += ["--set", f"{key}={value}"]
    return cmd


# Reads recall@5, MRR and context recall from the row evaluate just appended to results.csv. Returns three floats.
# KB:GOTCHA takes the last row, so it assumes nothing else appends to results.csv while a sweep runs.
def last_scores():
    row = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False).iloc[-1]
    return float(row["recall5"]), float(row["mrr"]), float(row["context_all"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid", nargs="+", metavar="KEY=v1,v2")
    ap.add_argument("--dry-run", action="store_true", help="list the runs without running them")
    args = ap.parse_args()

    cfg = load_config()
    grid = parse_grid(args.grid, cfg)
    check_prefixes(grid.get("embed_model", [cfg["embed_model"]]))
    combos = [dict(zip(grid, vals)) for vals in product(*grid.values())]   # cross product: one dict per run
    print(f"{len(combos)} run(s): " + " x ".join(f"{k} ({len(v)})" for k, v in grid.items()))
    if args.dry_run:
        seen = set()
        for c in combos:
            model = c.get("embed_model", cfg["embed_model"])
            new = model not in seen and not model_cached(model)
            seen.add(model)
            print("  " + ", ".join(f"{k}={v}" for k, v in c.items()) + ("   <- downloads the model" if new else ""))
        return
    # KB:GOTCHA the log stores the commit hash but not uncommitted edits; commit before a batch so rows are reproducible.
    if git_commit().endswith("+dirty"):
        print("WARNING: tracked files differ from the last commit; these rows will log '+dirty'.", file=sys.stderr)

    failed = []
    for n, combo in enumerate(combos, 1):
        label = ", ".join(f"{k}={v}" for k, v in combo.items())
        # KB:DECISION (§5.8) a model missing from the HF cache runs online (first run only; the download caches it), else offline.
        # yaml.safe_load reads "true" from the command line the same way config.yaml would; the reranker only needs
        # to be in the cache when this combination actually uses it.
        reranking = yaml.safe_load(str(combo.get("rerank_on", cfg["rerank_on"]))) is True
        online = not all(model_cached(m) for m in [combo.get("embed_model", cfg["embed_model"])]
                         + ([RERANK_MODEL] if reranking else []))
        env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
        if not online:
            env["HF_HUB_OFFLINE"] = "1"
        label += "  [online: downloading model]" if online else ""
        t0 = time.perf_counter()
        # KB:PRIVACY evaluate prints ids, counts and scores only; its output is still hidden unless the run fails.
        # One evaluate process per combination. A failed run is recorded and skipped, the sweep goes on and exits 1 at the end.
        done = subprocess.run(evaluate_cmd(combo), env=env, capture_output=True, text=True)
        if done.returncode:
            failed.append(label)
            print(f"[{n}/{len(combos)}] FAILED  {label}\n" + "\n".join(done.stderr.splitlines()[-8:]))
            continue
        r5, mrr, ctx = last_scores()
        print(f"[{n}/{len(combos)}] recall@5 {r5:6.1%}  MRR {mrr:.3f}  context {ctx:6.1%}  ({time.perf_counter() - t0:.0f}s)  {label}")

    print(f"\n{len(combos) - len(failed)} of {len(combos)} run(s) logged to {RESULTS_PATH}")
    if failed:
        print("failed: " + "; ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
