# journal-rag

Local search over a personal notes archive: ask a question, get the source notes back, and optionally a short answer that cites them. Everything runs on one laptop (a 16 GB MacBook); no note text goes to any hosted service.

This README has two parts: **how to run it**, and **a timeline of how the system was built and evaluated**, including what went wrong and what each step taught. `context.md` is the engineering spec; the timeline records what actually happened against it.

## Status (retrieval is settled; generation is next)

| Stage | State |
|---|---|
| Ingest, chunk, embed, dense/BM25/hybrid search, cited answers | done |
| Evaluation harness (retrieval, context recall, answer scoring, hand review) | done |
| Retrieval configuration | being redone top-down on the new dev set (`context.md` §7); previous lock: dense, bge-small, 150-token chunks, all kinds, no reranker |
| Answer quality | tuning done on the dev set (`context.md` §7 stages 4–5); holdout not yet run |
| Holdout run, MCP server and skill | not started |
| Tools and agent loop | skipped (spec 5.9) |

Current config (`config.yaml`): `BAAI/bge-small-en-v1.5`, `chunk_tokens: 150`, `overlap_tokens: 50`, `search_method: dense` with a small boost for rare question words (`rare_boost: 0.05`), `k_candidates: 50`, `k_final: 10`, `rerank_on: false`, answers from `gemma4:e4b` through Ollama with `prompt_version: v9` (list and fact questions get the whole top note; the best passage is printed last; links are cleaned out of the passages), graded by `gemma4:12b`.

## Running it

Run everything from the repo root. After the first model download, use offline mode so nothing is fetched:

```
export HF_HUB_OFFLINE=1
uv run python -m journal_rag.ingest            # raw .md notes -> notes.parquet
uv run python -m journal_rag.chunk             # -> chunks_<tokens>_<overlap>_<header>.parquet
uv run python -m journal_rag.embed             # embedding cache
uv run python -m journal_rag.check_embeddings  # run after any re-chunk or model change
uv run python -m journal_rag.search "question"
uv run python -m journal_rag.generate "question"
```

Evaluation:

```
uv run python -m journal_rag.prep_questions    # clean + validate + split questions.csv -> questions_clean.csv
uv run python -m journal_rag.evaluate          # dev split, retrieval + context recall, logs a row to eval/results.csv
uv run python -m journal_rag.evaluate --set k_final=12 --kinds personal
uv run python -m journal_rag.sweep search_method=dense,hybrid k_final=5,8
uv run python -m journal_rag.sweep chunk_tokens=150,250,400 --dry-run   # builds missing chunk files; drops no-op runs
uv run python -m journal_rag.compare           # one row per configuration, ties tested by paired bootstrap (on recall@5)
uv run python -m journal_rag.compare --metric budget   # context recall at equal tokens: use this across chunk sizes
uv run python -m journal_rag.compare_context   # re-ranker runs vs their no-rerank baselines, on context recall
uv run python -m journal_rag.compare --sizes   # disk per chunk_tokens x embed_model
uv run python -m journal_rag.evaluate --answers    # slow (~17 min); needs Ollama and free memory; keeps the Mac awake
uv run python -m journal_rag.judge             # local model grades the latest answers run against expected_answer
uv run python -m journal_rag.compare --metric judge   # answer runs ranked by the judge
uv run python -m journal_rag.review_answers init | summary | rescore   # summary also compares the judge with you
uv run python -m journal_rag.review_answers judge-check --run RUN_ID   # sheet: you vs judge vs phrase score, who is right
uv run python -m journal_rag.pass_at_k        # 5 judged dev runs of the current config: pass@j, pass^j
uv run python -m journal_rag.pass_at_k --split holdout --confirm-holdout   # once, at the very end
uv run python -m journal_rag.pass_at_k --set gold_context=true --k 3   # gold notes instead of retrieval (answerable only)
```

Search a notes folder from a local MCP client (spec §5.10). Any folder of `.md` files works, such as an Obsidian vault; `examples/notes` is a made-up one to try it on:

```
uv run python -m journal_rag.mcp_server --notes-dir examples/notes --build   # first index; later calls update it
```

Then add the server to the client's MCP config. Use absolute paths: clients start the server with a minimal `PATH`, so a bare `uv` is not found.

```json
{
  "mcpServers": {
    "notes": {
      "command": "/Users/<you>/.local/bin/uv",
      "args": ["--directory", "/path/to/journal-rag", "run", "python", "-m", "journal_rag.mcp_server",
               "--notes-dir", "/path/to/your/vault"],
      "env": {"HF_HUB_OFFLINE": "1"}
    }
  }
}
```

**Day One instead of a folder** (Mac): turn on Day One > Settings > Labs > MCP server, allow the journals to search, and keep the password lock off. Then build with `--dayone` in place of `--notes-dir ...`, and use the same in the client config (`"--dayone"` in `args`). The server reads entries through Day One's own MCP server (`get_entries` only, never its writing tools), fetches them all at most every 30 s (0.4 s for 436 entries) and re-embeds only entries whose text changed. If Day One cannot be read, the saved index answers and results carry a warning. `uv run python -m journal_rag.dayone_probe` checks what Day One returns, printing field names and counts, never entry text.

Tools: `search_notes`, `mentions_by_date` (notes that mention a name or keyword, newest or oldest first: to list or count them), `read_note`, and `ask_notes` (needs Ollama with `llm_model` pulled). `ask_notes` answers with the locked pipeline over all notes, or, for a question with a date in mind, over only the notes dated on `day` (a date, or words like "this past week") or the entries of the last (first) day that mentions `last_time_of` (`first_time_of`). By default the server offers a chat only `ask_notes` and `mentions_by_date` (`--tools all` adds `search_notes` and `read_note`): with every tool offered, the chat model often skipped `ask_notes` (see `tool_route_eval.py`).

**Chat page in the browser (recommended):** `uv run python -m journal_rag.web --dayone` (or `--notes-dir ~/Notes`) opens http://127.0.0.1:8765, a chat page served from this computer only. It runs the same pipeline as the terminal chat below and shows the same steps as they happen (route, search, answer model), then the answer, sources and tokens, plus the session's cost per question. "How many …" counts are by note title first ("Date with Sam"), else by mentions; "Did I … in November?" lists the notes from that period that name the person or thing (an entry with only a title counts); "When did I …" answers list the dates of the notes that name the thing; "in 2026" or "in March" limits the search to that period; a NOT FOUND gets a second look within the best-matching notes. Follow-ups work within one conversation (a browser tab, or a terminal session): "who did I go with?" is first rewritten by the local model to stand alone, shown as a step, then routed and answered as usual. "New chat" (or a new tab, or `/new` in the terminal) starts over; the conversation lives only in the tab. It listens on 127.0.0.1 only, refuses requests from other sites, loads nothing from the internet, and logs nothing; the conversation is gone when the tab is closed. Ctrl-C in the terminal stops it.

**Terminal chat:** `uv run python -m journal_rag.chat --dayone` (or `--notes-dir ~/Notes`). Every question runs the locked pipeline; no model decides whether to search. A date in the question ("March 15", "this past week", "last Tuesday") limits the search to the notes dated then; "the last/first time …" to the entries of that day; "how often …" lists the dates. Each reply first shows its steps (▸ route: how the notes were chosen and why; ▸ search: which notes; ▸ answer: the model, the citation check and its tokens), then the answer and its sources; `--quiet` hides the steps. `-q "question"` asks one and exits. At exit it prints the cost per question: tokens, seconds and estimated electricity (no API cost: everything runs locally; on the example notes about 800 prompt + 30 reply tokens and 5-6 s a question on an M2 Pro). In an MCP client such as oterm, the chat model decides whether to call a tool, and for some wordings it answers "not in your notes" without searching; neither oterm nor Ollama can force the call.

**Chat defaults for oterm:** oterm has no setting for default tools or context size, so run `ollama create gemma4-notes -f ollama/gemma4-notes.Modelfile` (e4b with temperature 0.1 and a context of 8192, no extra disk), pick `gemma4-notes` in new chats, and add `"--answer-model", "gemma4-notes"` to the server's `args` so `ask_notes` shares the loaded model. Tools are chosen per chat: keep one chat with the `notes` tools on and clear it instead of opening new ones. **Use a client whose model runs on this computer.** Every tool result holds note text, so a hosted client (Claude, ChatGPT) would send your notes to its provider; that is not supported.

Tests (made-up notes and fake models only; no data folder, Ollama or download needed): `uv run pytest`.

Style notes: `grep -rn "KB:" src` lists the inline knowledge comments (SPEC, DECISION, GOTCHA, PRIVACY, LIMIT, TODO). Import order is enforced with `uv run ruff check --select I --fix src`.

### Where things live

| What | Where |
|---|---|
| Code, config, scores | this repo |
| Notes, chunks, embeddings, questions, model replies, review sheets | a private data folder outside the repo (path in `config.yaml`) |
| One row per run: settings and metrics, no text | `eval/results.csv` |
| One file per run: question ids and scores, no text | `eval/per_question/<run_id>.csv` |

`context.md` section 2 has the privacy rules. In short: logs show ids, counts and scores, never note text, and the repo never contains note content.

### Source map

| Module | Job |
|---|---|
| `ingest.py`, `chunk.py`, `embed.py`, `check_embeddings.py` | notes to chunks to vectors, with sanity checks |
| `search.py` | dense, BM25 and hybrid (reciprocal rank fusion) search; optional rerank step |
| `rerank.py` | cross-encoder re-ranking (built, tested, switched off; see timeline) |
| `generate.py` | local LLM answer with a citation check |
| `prep_questions.py` | cleans and validates the question file, assigns dev/holdout |
| `evaluate.py` | retrieval metrics, context recall, answer scoring, run logging |
| `sweep.py`, `compare.py` | run a grid of settings; rank configurations by recall@5 with a significance test |
| `compare_context.py` | does re-ranking help context recall? each reranked run against its matching baseline |
| `review_answers.py` | your own verdicts on model replies, and how the automatic scorer and the judge compare |
| `judge.py` | a local model grades replies against your reference answers (y / p / n) |
| `pass_at_k.py` | pass@k and pass^k over repeated answer runs of one configuration |
| `textnorm.py` | text matching rules shared by the scorer and the validator |
| `mcp_server.py`, `vault.py` | MCP server over a notes folder; its index, updated by modified time |
| `topics.py`, `tag.py` | side project (spec §12): BERTopic topics, then a local model suggests tags per note from your vocabulary |

## Timeline

### 1. Pipeline first (spec steps 0 to 5)

Ingested 569 markdown notes (472 personal, 97 book highlights), chunked them at 400 tokens with 50 overlap (2,611 chunks), embedded with `bge-small`, and built dense, BM25 and hybrid search plus a local answer step that cites its sources. The hybrid choice at this point rested on a single question.

**Learned:** a token-count assert in `chunk.py` guards against silent truncation by the embedder, and a cache key built from the text means any edit to the notes forces a re-embed. Those two small guards prevented a class of silent errors for the rest of the project.

### 2. Building the measuring stick (spec steps 6 and 7)

Wrote 70+ evaluation questions across five categories plus unanswerable ones, split about two thirds `dev` and one third `holdout` (the holdout stays untouched until the end). `prep_questions.py` cleans the file, validates it against the notes archive and writes `questions_clean.csv`; the original is never modified.

Decisions made while writing `evaluate.py`:

- **Recall depends on what a question needs.** A `needs` column says `any` (one gold note is enough: a hit if any is in the top 5) or `all` (every gold note is needed: score the fraction found in the top 5).
- **A ceiling rule.** One list question needs 8 notes, so recall@5 can never exceed 62.5% for it. Questions like that are left out of the recall@5 average and reported at recall@20 and recall@50 instead.
- **Matching rule for answer phrases.** Whole-word matching only for digits-only items and items of 2 characters or fewer (`20`, `LA`, `No`); everything else only needs to start at a word start, so `Jan` still matches "January".
- **Every run logs its settings, git commit and a hash of the question file** to `eval/results.csv`, so a number can always be traced to the code and questions that produced it.

### 3. First baseline, and the hybrid assumption fails

On dev (about 41 scored questions), with 400-token chunks:

| Method | recall@5 |
|---|---|
| dense | 89.8% |
| hybrid | 86.2% |
| BM25 | 76.4% |

All three cleared the spec's go/no-go bar (about 70%). But hybrid, was not better than the simpler dense search.

### 4. Chunk size 150 beats 400

Dense recall@5 went from 89.8% to 97.6% at 150 tokens, with the gain concentrated in fact and multi-note questions. MRR barely moved, so the right note was not ranking higher; more gold notes were making it into the top 5.

**Learned:** at 97.6% the dev set is nearly saturated. Differences in later retrieval experiments are one or two questions, so retrieval stopped being the place to look for gains.

### 5. A fixed "10 points = tie" rule was the wrong tool

The first comparison table flagged any configuration within 10 points of the best as a tie. With about 41 questions that threshold is arbitrary: what matters is how many questions *changed outcome*, not the percentage gap. Replaced it with a **paired bootstrap**: every configuration is compared to the best one question by question (resampling questions 10,000 times with a fixed seed), and it is a tie only if the 95% interval of the difference includes 0.

This required saving per-question scores for every run (`eval/per_question/`), and the 10 existing runs were re-run once to produce them.

What the test said (dev, 13 configurations):

- 150-token chunks beat 400 for dense (7.7 points, interval 1.6 to 15.4). The old rule would have called it a tie.
- Dense beat hybrid (8.1, interval 0.8 to 17.1) and BM25 (about 20 points). BM25 without stemming was worse still (71.3 against 77.0 with it); stemming does not affect dense.
- Larger or smaller embedders (bge-base, MiniLM) could not be separated from bge-small, but three of those "ties" had an interval edge at exactly 0.0, the weakest possible verdict. bge-small stays: same score, smallest model.
- Searching only `personal` notes scored 4.1 points lower (interval 0.0 to 10.6). The drop was in opinion and multi-note questions, matching the spec's warning that commentary inside book-highlight notes is hidden when you filter them out. Kept all kinds.

**Learned:** a significance test changed three conclusions that a fixed rule had called ties. With a dozen configurations compared to the best, a few "differences" will be luck, and the best row is picked from the same data, so it is a candidate, not a finding.

### 6. The answer stage, and a laptop that ran out of memory

The first full answer run stalled on question 19. The cause was memory, not code: the answer model takes about 6.1 GB, and Firefox (around 11 GB across its processes), a day-old Pylance language server (4 GB) and Safari left no headroom. Swap climbed to 17.6 of 18.4 GB. Quitting the browsers and restarting the language server fixed it; the run now goes through `caffeinate -i` on a clean machine.

**Learned:** on a 16 GB machine the answer model leaves room for little else. Answer runs used to write results only at the end, with no output-length cap and no request timeout, so a stall lost the whole run. Now each reply is saved as it is made, the prompt asks for answers under 25 words (citations not counted) and output is capped at 1024 tokens as a runaway guard (a cut-off reply is flagged, not silently scored), each request times out after 180 s, and a stopped run continues with `evaluate --answers --resume RUN_ID`.

### 7. The automatic answer score was misleading

The first answer run scored 30% by the automatic check, with 72% of citation checks passing. Reading all 50 replies by hand, I judged 60% right (88% right or partly right). The automatic score never passed a reply I judged wrong, but it failed 16 of the 30 I judged right.

Diagnosis, in order:

1. The scorer needs every key phrase to appear, so reworded answers fail. That was the first explanation; it turned out to be incomplete.
2. All 16 failures were questions with a single "phrase". The question file had no `key_phrases` column; `expected_answer` held several phrases separated by `|`. In that mode the scorer looked for the whole cell, separators included, as one string, which a real reply almost never contains. (An early diagnosis assumed key-phrase mode; the data was not in it. Checking the actual column names first would have saved two rounds.)
3. `review_answers.py rescore` tried four rules on the 42 stored replies, with no model re-run:

| Rule | passes my "right" (22) | passes "partly" (14) | passes "wrong" (6) |
|---|---|---|---|
| whole cell as one phrase (old) | 6 | 1 | 0 |
| all `\|` phrases present (adopted) | 14 | 2 | 0 |
| any `\|` phrase present | 18 | 4 | 0 |
| all phrases, stemmed, any order | 14 | 2 | 0 |

Stemming added nothing. "All phrases" is now the rule; on those 50 replies it gives about 48%, against 60% by hand. It remains a lower bound.

My verdicts on the model's failures (20 of 42 answerable replies were partly or fully wrong): `incomplete` 9, `not_found` 8, `wrong` 2, `other` 1. The model rarely invents things, all 8 unanswerable questions were correctly declined, and the problems are missing items and giving up when the answer was in the notes.

**Learned:** validate an automatic metric against your own judgement before trusting it. A review sheet for 50 answers took less time than the confusion the wrong metric caused, and it gave a ground truth for testing scoring rules without re-running the model.

### 8. Where do the answers get lost? Context recall

Added a metric that needs no model: do the expected phrases appear in the top `k_final` chunks that generation would send? Results on 42 answerable questions:

| `k_final` | 3 | 5 | 8 | 12 | 16 | 50 |
|---|---|---|---|---|---|---|
| all phrases in context | 33.3% | 47.6% | 59.5% | 61.9% | 66.7% | 78.6% |

Two further findings:

- **The metric has a ceiling.** Only 85.7% of questions have all their phrases in their gold notes' own text, so six `expected_answer` cells do not literally appear in their notes (wording or typo problems). No retrieval change can get past that.
- **Headroom is specific.** Seven fact and list questions had their answer in the 50 candidates but not the top 8; four more were true retrieval misses; and six were the phrase problems above.

### 9. A cross-encoder reranker, tested and turned off

Built `rerank.py` (`bge-reranker-base`, re-ranks the 50 candidate chunks and keeps `k_final`). Result: at `k_final=5` context went from 47.6% to 54.8%; at 8 it went from 59.5% to 57.1%. It rescued only 2 of the 7 headroom questions and lost others; MRR dipped slightly. Gains and losses of one to three questions are inside the noise on 42 questions. It stays in the code behind `rerank_on: false`. Hybrid search (52.4% context) and BM25 (40.5%) did not help either.

**Learned:** the reranker was worth building because the context metric said there was headroom, and worth dropping because the same metric said it did not capture it. Cost was small (about 0.5 s per question, one extra download) but the result did not justify extra moving parts.

### Operational lessons

- A tracked results file made every later run in a sweep look "dirty" in the git tag; it is now excluded from that check.
- A "removed unused import" cleanup broke a later feature (`yaml` in `sweep.py`) until it was restored. Dry-runs do not exercise the real path, so an undefined-name lint now guards that.
- Sweeps go online only for the first run of an uncached model (embedder or reranker) and are offline otherwise; a new model must have an entry in `PREFIXES` first, checked before anything runs.
- Question-file edits change its hash, and `compare` only shows runs on the latest hash. That makes edits costly, so scoring-phrase fixes should be batched.

## What is left

1. Baseline answer run on the current question file with the corrected scorer, then your own review of the changed rows.
2. Generation fixes for the 9 `incomplete` replies: a prompt that asks for every item, passage order and grouping, and a larger `k_final` (12 to 16), which gets three more questions into context at the risk of the small model hedging.
3. Fix or exclude the six questions whose phrases are not in their gold notes.
4. Run the holdout once, on the final configuration, and write up results by category.
5. Optional: an MCP server and skill (spec 5.10). The deterministic tools and agent loop (5.9) are skipped.

Honest limits: the evaluation set is small (50 dev questions, 42 answerable), per-category cells have 5 to 12 questions, the answer metric is a lower bound that measures wording, and all tuning so far used dev only.
