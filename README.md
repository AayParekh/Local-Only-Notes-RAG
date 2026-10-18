# journal-rag

Local search over a personal notes archive. See `context.md` for the full spec.

Everything runs on the laptop; no note text leaves it. Run from the repo root, offline once models are downloaded:

```
export HF_HUB_OFFLINE=1
uv run python -m journal_rag.ingest            # notes.parquet
uv run python -m journal_rag.chunk             # chunks_<tokens>_<overlap>_<header>.parquet
uv run python -m journal_rag.embed             # embedding cache
uv run python -m journal_rag.check_embeddings  # sanity checks after any re-chunk or model change
uv run python -m journal_rag.search "question"
uv run python -m journal_rag.generate "question"
```

A fuller README with a synthetic notes set is planned (spec step 13).
