# KB:LEGEND greppable notes for future sessions: `grep -rn "KB:" src` (or one tag, e.g. `grep -rn "KB:GOTCHA" src`).
#   SPEC      the requirement the code implements, with the context.md section
#   DECISION  a choice that was made, and why
#   GOTCHA    a trap or non-obvious behaviour
#   PRIVACY   what may or may not be printed or logged
#   LIMIT     a known limitation or failure mode
#   TODO      a planned hook that does not exist yet
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

# KB:SPEC (§4) config keys every run logs. compare.py uses the same list (plus `kinds`) to tell configurations apart,
# so keep one definition. It lives here so compare/sweep need not import torch.
# KB:GOTCHA k_final changes only the answer stage and the context metric, never recall@5 unless rerank_on (then the
# candidates are re-ordered before the note-level cut too).
# KB:DECISION llm_model is logged so answer runs with different models are different configurations (§7 stage 4);
# retrieval scores do not depend on it. prompt_version likewise for stage 5 (generate.PROMPTS).
LOGGED_KEYS = ["embed_model", "chunk_tokens", "overlap_tokens", "header_on", "search_method",
               "bm25_stem", "k_candidates", "rrf_k", "k_final", "rerank_on", "llm_model", "prompt_version",
               "rare_boost", "rare_max_df", "think", "gold_context"]
# Value of a logged key for rows written before the key existed, so they still group with today's same configuration.
# KB:GOTCHA these describe old rows, not the current config: every row before llm_model was logged is a qwen3.5:4b run.
OLD_ROW_DEFAULTS = {"rerank_on": "False", "llm_model": "qwen3.5:4b", "prompt_version": "v1",
                    "rare_boost": "0", "rare_max_df": "0.01", "think": "False", "gold_context": "False"}
RERANK_MODEL = "BAAI/bge-reranker-base"   # KB:SPEC (§5.5)
RESULTS_PATH = Path("eval/results.csv")   # relative to the repo root, like config.yaml
# KB:SPEC (§5.7) one file per run (ids and scores only, no text); compare.py pairs them by question to test differences.
PER_QUESTION_DIR = RESULTS_PATH.parent / "per_question"
# Longest input (in tokens, [CLS]/[SEP] included) each embedder reads; models not listed read 512.
# KB:GOTCHA for MiniLM the limit is sentence-transformers' max_seq_length (256), not its tokenizer's model_max_length
# (512), so chunk.py's assert would pass and the embedder would truncate silently without this entry.
MODEL_MAX_TOKENS = {"sentence-transformers/all-MiniLM-L6-v2": 256}
DEFAULT_MAX_TOKENS = 512
# KB:DECISION (§5.2) chunks are sized with one tokenizer whatever the embedder, so every embedder embeds the same chunks
# (a fair comparison) and one chunks file per setting is valid for all; embed.py re-checks length in the model's own tokens.
CHUNK_TOKENIZER = "BAAI/bge-small-en-v1.5"


# KB:GOTCHA caffeinate -i stops idle sleep only: closing the lid still sleeps the Mac (unless on power with a display).
def keep_awake():
    """Keep macOS from idle-sleeping until this process exits (`caffeinate -i -w <pid>`); no-op without caffeinate."""
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        print("keeping the Mac awake until this run ends (caffeinate -i; closing the lid still sleeps it)")


def model_disk_mb(name):
    """Size of a model's files in the local Hugging Face cache, in MB, or None if it is not cached."""
    from huggingface_hub import (
        scan_cache_dir,  # lazy: only evaluate and compare need it
    )
    for repo in scan_cache_dir().repos:
        if repo.repo_id == name:
            return repo.size_on_disk / 1e6
    return None


def git_commit():
    # KB:GOTCHA the log stores the commit hash, not uncommitted edits; "+dirty" flags tracked files that differ from it.
    # results.csv is excluded: every run appends to it, so it would mark the rest of a sweep dirty.
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "--short", "HEAD") or "none"
    changed = git("status", "--porcelain", "--untracked-files=no", "--", ".", f":(exclude){RESULTS_PATH}")
    return commit + ("+dirty" if changed else "")


# KB:GOTCHA the default path is relative to the cwd, so every script must be run from the repo root.
def load_config(path="config.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    data_dir = Path(cfg["data_dir"]).expanduser().resolve()
    # KB:DECISION ingest scans only data_dir/raw, but note_ids are relative to data_dir (data_root), so they keep the
    # "raw/" prefix already used in questions.csv (spec open item 1). Dropping the prefix = re-ingest + edit every answer_note_ids.
    cfg["data_root"] = data_dir
    cfg["raw_dir"] = data_dir / "raw"
    cfg["processed_dir"] = data_dir / "processed"
    cfg["cache_dir"] = data_dir / "cache"
    # KB:SPEC (§2, §5.7) questions live in the private data folder; config.yaml may override with `questions_file`.
    cfg["questions_file"] = (Path(cfg["questions_file"]).expanduser().resolve()
                             if cfg.get("questions_file")
                             else data_dir / "eval" / "questions.csv")
    return cfg


# `--set key=value` for one run (evaluate, chunk, sweep). Values are typed like config.yaml: true, 400, hybrid, ...
def apply_overrides(cfg, pairs):
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or key not in cfg:
            sys.exit(f"--set {pair!r}: expected key=value with a key from config.yaml")
        cfg[key] = yaml.safe_load(value)


# KB:SPEC (§4) the file name encodes the chunking settings, so different settings never overwrite each other.
# The name does not encode the tokenizer because chunk.py always uses CHUNK_TOKENIZER.
def chunks_path(cfg):
    name = (f"chunks_{cfg['chunk_tokens']}_{cfg['overlap_tokens']}"
            f"_{int(cfg['header_on'])}.parquet")
    return cfg["processed_dir"] / name
