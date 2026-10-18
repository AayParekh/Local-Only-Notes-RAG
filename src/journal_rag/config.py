# KB:LEGEND greppable notes for future sessions: `grep -rn "KB:" src` (or one tag, e.g. `grep -rn "KB:GOTCHA" src`).
#   SPEC      the requirement the code implements, with the context.md section
#   DECISION  a choice that was made, and why
#   GOTCHA    a trap or non-obvious behaviour
#   PRIVACY   what may or may not be printed or logged
#   LIMIT     a known limitation or failure mode
#   TODO      a planned hook that does not exist yet
from pathlib import Path
import subprocess

import yaml

# KB:SPEC (§4) config keys every run logs. compare.py uses the same list (plus `kinds`) to tell configurations apart,
# so keep one definition. It lives here so compare/sweep need not import torch.
# KB:GOTCHA k_final changes only the answer stage and the context metric, never recall@5 unless rerank_on (then the
# candidates are re-ordered before the note-level cut too).
LOGGED_KEYS = ["embed_model", "chunk_tokens", "overlap_tokens", "header_on", "search_method",
               "bm25_stem", "k_candidates", "rrf_k", "k_final", "rerank_on"]
# Value of a logged key for rows written before the key existed, so they still group with today's same configuration.
OLD_ROW_DEFAULTS = {"rerank_on": "False"}
RERANK_MODEL = "BAAI/bge-reranker-base"   # KB:SPEC (§5.5)
RESULTS_PATH = Path("eval/results.csv")   # relative to the repo root, like config.yaml
# KB:SPEC (§5.7) one file per run (ids and scores only, no text); compare.py pairs them by question to test differences.
PER_QUESTION_DIR = RESULTS_PATH.parent / "per_question"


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


# KB:SPEC (§4) the file name encodes the chunking settings, so different settings never overwrite each other.
def chunks_path(cfg):
    name = (f"chunks_{cfg['chunk_tokens']}_{cfg['overlap_tokens']}"
            f"_{int(cfg['header_on'])}.parquet")
    return cfg["processed_dir"] / name
