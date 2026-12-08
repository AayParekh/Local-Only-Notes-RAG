# journal-rag

Spec: `context.md`. Local-only notes search; no note text goes to any third party.

- Never read or print anything under `~/Documents/journal-data/` (see `.claude/settings.json`). The user runs scripts that touch real data.
- Inline knowledge lives in greppable comments: `grep -rn "KB:" src`. Tags: SPEC, DECISION, GOTCHA, PRIVACY, LIMIT, TODO (legend in `src/journal_rag/config.py`). Add one when you learn a non-obvious fact; keep them to one or two lines.
- Run scripts from the repo root with `HF_HUB_OFFLINE=1 uv run python -m journal_rag.<package>.<module>` (packages: `core`, `app`, `evals`, `tags`; `core` must not import the others).
- Import order is enforced by ruff's isort rules (configured to mimic simple-import-sort): `uv run ruff check --select I --fix src`.
