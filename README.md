# journal-rag

Ask questions about your own notes and get short answers that cite the notes they came from. Everything runs on your
own computer: the search model, the answer model and the index. No note text is sent to any hosted service.

It reads a folder of Markdown files (an Obsidian vault, for example) or a Day One journal. You can use it from a chat
page in your browser, a terminal chat, or a local MCP client.

**Deployed agent:** <https://github.com/AayParekh/Local-Only-Notes-RAG>. This is the code to run, not a hosted web app:
the agent runs on your own computer, because hosting it would mean sending note text to someone else's server. To use
it, [install it](#install) and follow the [three tasks to try](#three-tasks-to-try) on the made-up example notes.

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
git clone https://github.com/AayParekh/Local-Only-Notes-RAG.git journal-rag && cd journal-rag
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

## Three tasks to try

For graders. All three use the made-up notes in [`examples/notes`](examples/notes). After [installing](#install), start
the chat page and leave the terminal open:

```sh
uv run python -m journal_rag.app.web --notes-dir examples/notes
```

The page opens at http://127.0.0.1:8765 and its header reads "11 notes · gemma4:e4b · prompt v14" and today's date.
The first answer can take about a minute while the models load; later ones take a few seconds to half a minute. Each
answer has a folded "steps" line above it: click it to see what the agent did. The wording of an answer may differ a
little from what is shown here.

### 1. A cited answer, then a follow-up

1. Type `Who did I go to Oaxaca with?` and press Enter.
2. You should see an answer naming **Sam**, with a quote from the note and a highlighted citation number. Under
   "Sources" is **Oaxaca trip**; click it, or the number, to read the passage the model was given.
3. Without pressing "New chat", type `What did we make in the cooking class?`
4. You should see **mole amarillo and tortillas**. The steps show the question rewritten to stand alone, as
   "What did I and Sam make in the cooking class in Oaxaca?".
5. You should also see a warning that the citation check was flagged: the model cited passages without quoting them,
   and the check caught it. This is expected.

### 2. A question limited to a period

1. Press "New chat".
2. Type `Did I call Mum in March 2026?`
3. You should see **yes**, citing the note **2026-03-14**, then a list of the notes from March that name Mum (that one
   note).
4. Open the steps. A fixed date rule turned "in March 2026" into 2026-03-01 to 2026-03-31, the model named the person
   (`"kind": "did", "target": "Mum"`) in the router call, and only 1 note was searched.

### 3. A question the notes can't answer

1. Press "New chat".
2. Type `What is my blood type?`
3. You should see **NOT FOUND** and no made-up answer. The passages are listed as "Passages read · none cited".
4. Open the steps. After the first NOT FOUND, the agent took a second look at the 4 best-matching notes before giving
   up.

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

You can rate answers on the page. Ratings are optional and, apart from the index, the only thing written to disk: they go to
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
terminal chats don't have this problem: they always search.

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
results. [DESIGN.md](DESIGN.md) covers the design and the method; each experiment and the per-category results are in
[`context.md`](context.md) §7.

## Known limitations

- **"Which is the latest?" questions** (a value that changed over time) are weak: the system can't reliably tell which
  of several notes is newest.
- **Questions that combine several notes** are answered correctly only about half the time.
- **Date questions** (last time, how often, on a given day) were checked by hand but not scored.
- **No Notion support** yet. The MCP server is lightly tested with clients; the browser and terminal chats are the
  main way to use it.
- Only Markdown text is indexed; PDFs, images and other attachments are skipped.

## Concepts used

Source paths are under [`src/journal_rag/`](src/journal_rag). The agent follows a fixed pipeline: the code decides the
steps, and a model is asked only for specific decisions. Two of them come up below. The **router call** names the kind
and target of a question with a cue word such as last, first or how many (`last` + `Sam`), which picks the notes to
search. The **labeller** sorts every question as fact, pick, list, multi-note or opinion, which picks the answer prompt.
A tool-calling agent loop was considered and not built (`context.md` §5.9).

### Tools and harnesses

| Concept | How it is used | File |
|---|---|---|
| Structured output | A JSON schema forces the model's reply in the labeller and the router call, when rewriting a follow-up and when judging an answer | [`core/router.py`](src/journal_rag/core/router.py), [`app/chat.py`](src/journal_rag/app/chat.py), [`evals/judge.py`](src/journal_rag/evals/judge.py) |
| Guardrails | Every citation is checked against the passages; models that don't run locally are refused; the web page rejects other sites | [`core/generate.py`](src/journal_rag/core/generate.py), [`core/llm.py`](src/journal_rag/core/llm.py), [`app/web.py`](src/journal_rag/app/web.py) |
| Dynamic instructions | The system prompt is chosen per question, by the labeller's category | [`core/generate.py`](src/journal_rag/core/generate.py), [`core/router.py`](src/journal_rag/core/router.py) (the labeller) |

### Reasoning

| Concept | How it is used | File |
|---|---|---|
| Reasoning | Thinking mode is a setting, off by default; turning it on was tested and not kept (`context.md` §7) | [`core/generate.py`](src/journal_rag/core/generate.py), [`config.yaml`](config.yaml) |
| Inspecting reasoning tokens | With thinking on, each reply's thinking text is saved beside it for reading | [`core/generate.py`](src/journal_rag/core/generate.py), [`evals/evaluate.py`](src/journal_rag/evals/evaluate.py) |

### Evaluation

| Concept | How it is used | File |
|---|---|---|
| Offline eval suite | A gold dataset with deterministic checks. The questions are private, so only scores are in the repo (`eval/`) | [`evals/evaluate.py`](src/journal_rag/evals/evaluate.py), [`evals/scoring.py`](src/journal_rag/evals/scoring.py) |
| Model-as-a-judge | A local model grades against a reference answer and a rubric | [`evals/judge.py`](src/journal_rag/evals/judge.py) |
| pass@1, pass@k, pass^k | Over repeated runs of one configuration | [`evals/pass_at_k.py`](src/journal_rag/evals/pass_at_k.py) |
| Online evals | Live replies get the citation check and optional user ratings; rated questions can be replayed and judged | [`app/feedback.py`](src/journal_rag/app/feedback.py), [`evals/replay.py`](src/journal_rag/evals/replay.py) |
| Hill-climbing write-up | Each experiment, its decision rule and its result (§7) | [`context.md`](context.md) |

### RAG and data access

| Concept | How it is used | File |
|---|---|---|
| Semantic RAG | Embedding search over note chunks, then a cited answer | [`core/embed.py`](src/journal_rag/core/embed.py), [`core/search.py`](src/journal_rag/core/search.py), [`core/generate.py`](src/journal_rag/core/generate.py) |
| Reranking | A cross-encoder; built and tested, off by default | [`core/rerank.py`](src/journal_rag/core/rerank.py) |
| Hybrid search | Dense and BM25 combined by reciprocal rank fusion; built and tested, off by default | [`core/search.py`](src/journal_rag/core/search.py) |
| Named entity matching | The router call names the person, place or thing asked about, and notes are matched on those words | [`app/chat.py`](src/journal_rag/app/chat.py), [`app/mcp_server.py`](src/journal_rag/app/mcp_server.py) |
| Permissions on data access | Day One is only ever read; the MCP tools are read-only and only two are offered by default | [`app/dayone.py`](src/journal_rag/app/dayone.py), [`app/mcp_server.py`](src/journal_rag/app/mcp_server.py) |

### Multi-agent patterns

| Concept | How it is used | File |
|---|---|---|
| Router pattern | Date rules and the router call send each question down a path (dated, last or first time, count, all notes); the labeller then picks its answer prompt. The paths are code, not separate agents | [`app/chat.py`](src/journal_rag/app/chat.py) (router call), [`core/router.py`](src/journal_rag/core/router.py) (labeller) |

### Memory and context

| Concept | How it is used | File |
|---|---|---|
| Context trimming or truncation | Only the last 3 turns are kept, each cut to 800 characters; long notes are cut to fit | [`app/chat.py`](src/journal_rag/app/chat.py), [`core/generate.py`](src/journal_rag/core/generate.py) |

### MCP

| Concept | How it is used | File |
|---|---|---|
| Third-party MCP server | Day One's own server supplies journal entries (needs Day One to try) | [`app/dayone.py`](src/journal_rag/app/dayone.py) |
| Your own MCP server | Serves the notes to a local MCP client | [`app/mcp_server.py`](src/journal_rag/app/mcp_server.py) |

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
context.md       the engineering spec and decision log
```

`app`, `evals` and `tags` build on `core`; `core` depends on nothing but `config`.

## Privacy

Everything runs locally: embeddings in-process, answers through Ollama on your machine. Logs and evaluation files hold
ids, counts and scores, never note text. The repo contains no real notes. The rules are in `context.md` §2.
