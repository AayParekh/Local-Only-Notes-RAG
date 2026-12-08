# journal-rag

Ask questions about your own notes and get short answers that cite the notes they came from. Everything runs on your
own computer: the search model, the answer model and the index. No note text is sent to any hosted service.

It reads a folder of Markdown files (an Obsidian vault, for example) or a Day One journal. You can use it from a chat
page in your browser, a terminal chat, or a local MCP client.

## Features

- **Cited answers.** Each answer cites numbered passages, and every citation is checked against the passages the model
  was given. The model answers "not found" instead of guessing.
- **Date-aware questions.** "What did I do last Tuesday?", "When was the last time I saw Sam?", "How many times did I
  go running in March?" are read with fixed rules, and only the notes from that period are searched.
- **Follow-up questions.** Questions like "who did I go with?" are rewritten to stand alone, using the earlier turns of
  the conversation.
- **Visible steps.** Each reply shows how the notes were chosen, which notes were searched, the model used and whether
  the citations held.
- **Incremental index.** Only notes that changed are re-embedded. Day One entries are fetched through Day One's own MCP
  server, read-only.

## Requirements

- macOS on Apple Silicon with 16 GB of memory (tested on an M2 Pro). Other platforms are untested.
- [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.
- [Ollama](https://ollama.com) with the answer model pulled: `ollama pull gemma4:e4b`. This takes about 10 GB of disk.
- The embedding model (`BAAI/bge-small-en-v1.5`, about 130 MB) is downloaded on first use.

## Install

```sh
git clone <this repo> && cd journal-rag
uv sync
```

## Quick start

Try it on the made-up notes in [`examples/notes`](examples/notes):

```sh
uv run python -m journal_rag.app.web --notes-dir examples/notes
```

This builds the index (a few seconds) and opens http://127.0.0.1:8765. Ask something like "What did I eat in Oaxaca?".
The first question takes about 25 s while the answer model loads. After that, each question takes about 5 s.

Once the embedding model is downloaded, set `HF_HUB_OFFLINE=1` so nothing is fetched from the internet:

```sh
export HF_HUB_OFFLINE=1
```

## Usage

### Choosing your notes

| Source | Flag |
|---|---|
| A folder of `.md` files | `--notes-dir ~/path/to/vault` (or set `NOTES_DIR`) |
| Day One (Mac) | `--dayone` |

The index is kept in `~/.cache/journal-rag/<source>` (change with `--index-dir`). For Day One, first turn on Day One >
Settings > Labs > MCP server, allow the journals you want to search, and keep the password lock off. If Day One can't be
read, the saved index answers and the reply carries a warning. `python -m journal_rag.app.dayone_probe` shows what Day One
returns (field names and counts only, never entry text).

### Browser chat (recommended)

```sh
uv run python -m journal_rag.app.web --dayone            # or --notes-dir ~/Notes
```

The page is served on 127.0.0.1 only, refuses requests from other sites and loads nothing from the internet. A
conversation lives only in its browser tab. Options: `--port` (default 8765) and `--no-browser`.

You can rate answers on the page. Ratings are optional and are the only thing ever written to disk: they go to
`<index dir>/feedback.jsonl`, readable only by you. `python -m journal_rag.app.feedback` prints counts and writes an
export with no note text in it.

### Terminal chat

```sh
uv run python -m journal_rag.app.chat --dayone           # or --notes-dir ~/Notes
uv run python -m journal_rag.app.chat --notes-dir ~/Notes -q "question"   # ask one question and exit
```

`/new` starts a new conversation and `--quiet` hides the steps. On exit, the chat prints the tokens and time used per
question.

### MCP server

For MCP clients whose model also runs on your computer. Build the index first:

```sh
uv run python -m journal_rag.app.mcp_server --notes-dir ~/Notes --build
```

Then add the server to the client's config, using absolute paths (clients start servers with a minimal `PATH`):

```json
{
  "mcpServers": {
    "notes": {
      "command": "/Users/<you>/.local/bin/uv",
      "args": ["--directory", "/path/to/journal-rag", "run", "python", "-m", "journal_rag.app.mcp_server",
               "--notes-dir", "/path/to/your/vault"],
      "env": {"HF_HUB_OFFLINE": "1"}
    }
  }
}
```

By default the server offers two tools:

- `ask_notes`: a cited answer, optionally limited to a `day`, or to the `last_time_of` / `first_time_of` something.
- `mentions_by_date`: notes that mention given words, by date.

`--tools all` adds `search_notes` and `read_note`.

> **Use only a client whose model runs locally.** Tool results contain note text, so a hosted client (Claude, ChatGPT)
> would send your notes to its provider.

A small local chat model may still answer without calling a tool, and Ollama can't force a tool call. The browser and
terminal chats don't have this problem: they always search. For [oterm](https://github.com/ggozad/oterm), run
`ollama create gemma4-notes -f ollama/gemma4-notes.Modelfile`, choose `gemma4-notes` in the chat, and add
`"--answer-model", "gemma4-notes"` to the server's `args`, so one copy of the model serves both.

## Configuration

Settings are in [`config.yaml`](config.yaml). The defaults were chosen by evaluation on one person's journal:

| Setting | Value |
|---|---|
| Embedder | `BAAI/bge-small-en-v1.5` |
| Chunks | 150 tokens, 50 overlap |
| Search | dense, with a small boost for rare question words |
| Passages sent to the model | 10 |
| Answer model | `gemma4:e4b`, prompt `v14` |

`data_dir` and `questions_file` are used only by the evaluation scripts.

## Results

The best configuration answered 48.2% of 44 held-out questions correctly, against 35.5% for the starting
configuration. Answers were graded by a local judge model (`gemma4:12b`) that had been checked against hand grading.
The current prompt (v14) averaged 51.5% over three runs on the same questions. Those questions had already been used
once, so 51.5% is a check that the later prompts didn't make things worse, not a fresh score.

Every setting was tuned on one person's journal, so on other notes treat them as reasonable defaults, not tested
results. The design doc covers the method, the experiments and the per-category results.

## Known limitations

- **"Which is the latest?" questions** (a value that changed over time) are weak: the system can't reliably tell which
  of several notes is newest.
- **Questions that combine several notes** are answered correctly only about half the time.
- **Date questions** (last time, how often, on a given day) were checked by hand but not scored.
- **No Notion support** yet, and no MCP client other than oterm has been tried.
- Only Markdown text is indexed; PDFs, images and other attachments are skipped.

## Development

```sh
uv run pytest                              # made-up notes and fake models only; no Ollama or download needed
uv run ruff check --select I --fix src     # import order
grep -rn "KB:" src                         # inline design notes: SPEC, DECISION, GOTCHA, PRIVACY, LIMIT, TODO
```

### Evaluation

The evaluation scripts read a private question set from `data_dir` in `config.yaml`. Logs record ids, counts and
scores only, never note text: one row per run in [`eval/results.csv`](eval/results.csv), one file per run in
`eval/per_question/`.

```sh
uv run python -m journal_rag.core.ingest && uv run python -m journal_rag.core.chunk && uv run python -m journal_rag.core.embed
uv run python -m journal_rag.evals.evaluate                     # retrieval metrics on the dev split
uv run python -m journal_rag.evals.sweep chunk_tokens=150,250 k_final=5,10
uv run python -m journal_rag.evals.compare                      # configurations ranked, ties by paired bootstrap
uv run python -m journal_rag.evals.evaluate --answers           # answer run (slow; needs Ollama)
uv run python -m journal_rag.evals.judge                        # grade the latest answer run
uv run python -m journal_rag.evals.variant_check --new v15      # a prompt version against the current one
uv run python -m journal_rag.evals.pass_at_k                    # pass@k over repeated runs
```

### Layout

```
src/journal_rag/
  config.py      settings from config.yaml, shared by everything
  core/          chunking, embedding, search, question routing and cited answers
  app/           browser chat, terminal chat, MCP server, folder and Day One sources
  evals/         question set, evaluation runs, the judge, comparisons and one-off checks
  tags/          side project: tag suggestions from topic clusters
tests/           made-up notes and fake models only
examples/notes/  a made-up vault for the quick start and the tests
eval/            run logs: ids, settings and scores, no note text
ollama/          chat-model presets for oterm
context.md       the engineering spec and decision log
```

`app`, `evals` and `tags` build on `core`; `core` depends on nothing but `config`.

## Privacy

Everything runs locally: embeddings in-process, answers through Ollama on your machine. Logs and evaluation files hold
ids, counts and scores, never note text. The repo contains no real notes. The rules are in `context.md` §2.
