"""sweep.py - run evaluate over a grid of settings (retrieval only, dev split).

    HF_HUB_OFFLINE=1 uv run python -m journal_rag.evals.sweep search_method=dense,bm25,hybrid bm25_stem=true,false
    uv run python -m journal_rag.evals.sweep kinds=all,personal --dry-run      # just list the runs
    uv run python -m journal_rag.evals.sweep chunk_tokens=150,250,400 embed_model=BAAI/bge-small-en-v1.5,BAAI/bge-base-en-v1.5

Each KEY=v1,v2 is a config.yaml key (or `kinds`: all, personal, quotes, or personal+quotes). The runs are the cross
product, one `python -m journal_rag.evals.evaluate` process per combination, each appending a row to eval/results.csv.
Compare them with `python -m journal_rag.evals.compare` (`--metric budget` across chunk sizes; see context.md §7).

Before running, the grid is pruned (the dry run shows what was dropped and why):
  - a knob search.py ignores under a combination's settings is removed from it, and duplicates are dropped:
    bm25_stem with search_method=dense, rrf_k unless search_method=hybrid. Those runs would only add identical rows
    that compare reports as ties.
  - a combination whose chunks are longer than its embedder reads (MiniLM: 256 tokens) is skipped.

Chunk settings (chunk_tokens, overlap_tokens, header_on) can be swept: a combination whose chunks file is missing, or
older than notes.parquet, runs `python -m journal_rag.core.chunk --set ...` first, and evaluate embeds the new chunks on
its cache miss.
Run check_embeddings.py once on a new chunk size if you want the alignment check; the sweep does not.

Every run is offline (HF_HUB_OFFLINE=1). An embedding model (or, with rerank_on=true, the reranker) that is not fully
in the Hugging Face cache (config, tokenizer and weights) is downloaded first, once, in a separate step (model files
only, no note text); if that fails, the runs that need it are skipped. Every embed_model must already have an entry in
PREFIXES (embed.py), checked before anything runs.
Never touches the holdout, and never passes --answers: run those yourself on the top two or three configurations.
Keeps the Mac from idle-sleeping until the sweep ends (caffeinate -i; closing the lid still sleeps it).
Prints settings, scores and index sizes only (the output of evaluate and chunk is hidden unless a run fails);
`compare --sizes` tabulates the sizes per chunk_tokens x embed_model.
"""
import argparse
from itertools import product
import os
import subprocess
import sys
import time

import pandas as pd
import yaml

from journal_rag.config import (
    apply_overrides,
    chunks_path,
    DEFAULT_MAX_TOKENS,
    git_commit,
    keep_awake,
    load_config,
    MODEL_MAX_TOKENS,
    RERANK_MODEL,
    RESULTS_PATH,
)

KINDS = "kinds"   # not a config key: evaluate takes it as --kinds, so it can be swept like one
CHUNK_KEYS = ("chunk_tokens", "overlap_tokens", "header_on", "embed_model")   # what chunk.py reads (model = length limit)
# KB:DECISION (§5.8) knobs search.py does not read under some settings; a run varying only these is a duplicate.
# k_candidates is not here: even for dense without rerank it caps the candidate list (MRR, recall@20/50, budget).
IGNORED = {"bm25_stem": lambda c: c["search_method"] == "dense",
           "rrf_k": lambda c: c["search_method"] != "hybrid",
           "rare_max_df": lambda c: not float(c.get("rare_boost", 0) or 0)}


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


# The config one combination runs with: config.yaml plus its overrides, typed the way evaluate will type them.
def combo_cfg(cfg, combo):
    c = dict(cfg)
    apply_overrides(c, [f"{k}={v}" for k, v in combo.items() if k != KINDS])
    return c


# Drops ignored knobs and duplicate runs, and skips chunks too long for the embedder. Returns (runs, notes on what went).
def prune(combos, cfg):
    runs, seen, notes = [], set(), {}
    for combo in combos:
        c = combo_cfg(cfg, combo)
        # KB:GOTCHA n_tokens counts [CLS]/[SEP], so a chunk can be chunk_tokens + 2 long (see chunk.py)
        limit = MODEL_MAX_TOKENS.get(c["embed_model"], DEFAULT_MAX_TOKENS)
        if int(c["chunk_tokens"]) + 2 > limit:
            why = f"chunk_tokens={c['chunk_tokens']} is longer than {c['embed_model']} reads ({limit})"
            notes[why] = notes.get(why, 0) + 1
            continue
        kept = dict(combo)
        for key, ignored in IGNORED.items():
            if key in kept and ignored(c):
                del kept[key]
        sig = tuple(sorted(kept.items()))
        if sig in seen:
            dropped = [k for k in combo if k not in kept]
            why = f"duplicate once {', '.join(dropped)} is ignored (search_method={c['search_method']})"
            notes[why] = notes.get(why, 0) + 1
            continue
        seen.add(sig)
        runs.append(kept)
    return runs, notes


# Fails before any run starts if an embed_model has no PREFIXES entry, so a typo cannot waste half a sweep.
def check_prefixes(models):
    from journal_rag.core.embed import PREFIXES  # lazy: importing embed pulls in torch
    missing = [m for m in models if m not in PREFIXES]
    if missing:
        sys.exit(f"no PREFIXES entry in embed.py for: {', '.join(missing)} (query/document prefixes), add it first.")


WEIGHTS = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin")
# Alternative formats nothing here loads; skipped so a first download fetches only what sentence-transformers reads.
NOT_NEEDED = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot"]


# True if config, tokenizer and weights are all in the local Hugging Face cache, i.e. running it needs no download.
# KB:GOTCHA config.json alone is not enough: a first load that crashed (e.g. a missing package) leaves config and
# weights cached without the tokenizer, and every later offline run then fails on the missing files.
def model_cached(name):
    from huggingface_hub import try_to_load_from_cache
    def have(f):
        return isinstance(try_to_load_from_cache(name, f), str)
    return have("config.json") and have("tokenizer_config.json") and any(have(w) for w in WEIGHTS)


# Downloads every file of a model (model files only, no note text) in a separate process with network access, so a
# crash while loading can never leave a half-fetched model. Returns an error message, or None on success.
def fetch_model(name):
    code = ("import sys; from huggingface_hub import snapshot_download; "
            f"snapshot_download(sys.argv[1], ignore_patterns={NOT_NEEDED!r})")
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    done = subprocess.run([sys.executable, "-c", code, name], env=env, capture_output=True, text=True)
    return None if done.returncode == 0 else "\n".join(done.stderr.strip().splitlines()[-3:])


# Builds the evaluate command for one combination: always the dev split, `kinds` as --kinds (omitted for "all"),
# every other key as --set key=value. Never passes --answers or touches the holdout.
def evaluate_cmd(combo):
    cmd = [sys.executable, "-m", "journal_rag.evals.evaluate", "--split", "dev"]
    for key, value in combo.items():
        if key == KINDS:
            if value != "all":
                cmd += ["--kinds", *value.split("+")]
        else:
            cmd += ["--set", f"{key}={value}"]
    return cmd


# True if the chunks file is missing or older than notes.parquet (notes re-ingested since it was built).
def needs_chunking(ccfg):
    path, notes = chunks_path(ccfg), ccfg["processed_dir"] / "notes.parquet"
    return not path.exists() or (notes.exists() and path.stat().st_mtime < notes.stat().st_mtime)


# The chunk.py command that builds this combination's chunks file (only the keys chunk.py reads).
def chunk_cmd(combo):
    cmd = [sys.executable, "-m", "journal_rag.core.chunk"]
    for key in CHUNK_KEYS:
        if key in combo:
            cmd += ["--set", f"{key}={combo[key]}"]
    return cmd


# Reads the scores from the row evaluate just appended to results.csv: recall@5, MRR, context recall at k_final,
# context recall within the token budget.
# KB:GOTCHA takes the last row, so it assumes nothing else appends to results.csv while a sweep runs.
def last_scores():
    row = pd.read_csv(RESULTS_PATH, dtype=str, keep_default_na=False).iloc[-1]
    index_mb = float(row["vectors_mb"]) + float(row["chunks_mb"])
    return (float(row["recall5"]), float(row["mrr"]), float(row["context_all"]), float(row["context_budget_all"]),
            f"{row['n_chunks']} chunks, {index_mb:.1f} MB")


def label_of(combo):
    return ", ".join(f"{k}={v}" for k, v in combo.items()) or "(config.yaml as is)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid", nargs="+", metavar="KEY=v1,v2")
    ap.add_argument("--dry-run", action="store_true", help="list the runs without running them")
    args = ap.parse_args()

    cfg = load_config()
    grid = parse_grid(args.grid, cfg)
    check_prefixes(grid.get("embed_model", [cfg["embed_model"]]))
    combos = [dict(zip(grid, vals)) for vals in product(*grid.values())]   # cross product: one dict per combination
    runs, notes = prune(combos, cfg)
    print(f"{len(combos)} combination(s): " + " x ".join(f"{k} ({len(v)})" for k, v in grid.items())
          + (f"; {len(runs)} run(s) after pruning" if notes else ""))
    for why, n in notes.items():
        print(f"  dropped {n}: {why}")
    if args.dry_run:
        seen_models, seen_chunks = set(), set()
        for c in runs:
            ccfg = combo_cfg(cfg, c)
            model, path = ccfg["embed_model"], chunks_path(ccfg)
            marks = []
            if path not in seen_chunks and needs_chunking(ccfg):
                marks.append(f"builds {path.name} first")
            if model not in seen_models and not model_cached(model):
                marks.append("downloads the model")
            seen_models.add(model)
            seen_chunks.add(path)
            print("  " + label_of(c) + (f"   <- {'; '.join(marks)}" if marks else ""))
        return
    # KB:GOTCHA the log stores the commit hash but not uncommitted edits; commit before a batch so rows are reproducible.
    if git_commit().endswith("+dirty"):
        print("WARNING: tracked files differ from the last commit; these rows will log '+dirty'.", file=sys.stderr)
    keep_awake()   # the child chunk/evaluate processes are covered too: caffeinate waits for this process

    # KB:DECISION (§5.8) models missing from the HF cache are downloaded once, up front; every run is then offline.
    # yaml.safe_load reads "true" from the command line the same way config.yaml would; the reranker is only fetched
    # when some combination actually uses it.
    needed = {combo_cfg(cfg, c)["embed_model"] for c in runs}
    if any(yaml.safe_load(str(combo_cfg(cfg, c)["rerank_on"])) is True for c in runs):
        needed.add(RERANK_MODEL)
    unusable = set()
    for m in sorted(needed):
        if not model_cached(m):
            print(f"downloading {m} (model files only) ...")
            err = fetch_model(m)
            if err:
                unusable.add(m)
                print(f"  download failed, runs with it are skipped:\n  {err}")
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    env["HF_HUB_OFFLINE"] = "1"

    failed = []
    for n, combo in enumerate(runs, 1):
        label = label_of(combo)
        ccfg = combo_cfg(cfg, combo)
        uses = {ccfg["embed_model"]} | ({RERANK_MODEL} if yaml.safe_load(str(ccfg["rerank_on"])) is True else set())
        if uses & unusable:
            failed.append(label)
            print(f"[{n}/{len(runs)}] SKIPPED (model not downloaded)  {label}")
            continue
        t0 = time.perf_counter()
        # KB:PRIVACY chunk and evaluate print ids, counts and scores only; their output is still hidden unless a run fails.
        # A failed step is recorded and skipped, the sweep goes on and exits 1 at the end.
        steps = ([("chunk", chunk_cmd(combo))] if needs_chunking(ccfg) else []) + [("evaluate", evaluate_cmd(combo))]
        for step, cmd in steps:
            if step == "chunk":
                print(f"[{n}/{len(runs)}] chunking {chunks_path(ccfg).name} ...")
            done = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if done.returncode:
                break
        if done.returncode:
            failed.append(label)
            print(f"[{n}/{len(runs)}] FAILED ({step})  {label}\n" + "\n".join(done.stderr.splitlines()[-8:]))
            continue
        r5, mrr, ctx, bud, size = last_scores()
        print(f"[{n}/{len(runs)}] recall@5 {r5:6.1%}  MRR {mrr:.3f}  context@k {ctx:6.1%}  budget {bud:6.1%}"
              f"  ({time.perf_counter() - t0:.0f}s; {size})  {label}")

    print(f"\n{len(runs) - len(failed)} of {len(runs)} run(s) logged to {RESULTS_PATH}")
    if failed:
        print("failed: " + "; ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
