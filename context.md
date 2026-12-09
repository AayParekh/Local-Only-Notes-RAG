# Notes search: engineering spec

Local search over a personal notes archive. Answers questions like "how much weight can I squat?", returns the source notes, and optionally writes a short answer that cites them.

Status markers: **[done]** built and run, **[code written]** code exists but not yet run on real questions, **[planned]** not built.

## 1. Goal and scope

**In scope**
- Ingest `.md` notes; chunk; embed; dense search; BM25; hybrid fusion (RRF); `kind` filter; cross-encoder reranker (as an experiment); local LLM answer with citations.
- Eval harness, sweep tool and comparison table; every configuration scored on the same questions.
- Deterministic tools (`read_note`, `grep`, `extract_numbers`) and an optional agent loop.
- An MCP server (and a skill that wraps it) so a user of Obsidian, Notion or Day One can search their own notes from an MCP client (§5.10).
- Side project, outside the main plan and its eval: tag suggestions (§12).

**Out of scope for now**
- Dates, time filters, event calendars.
- Attachments (images, PDFs, Word files). Revisit PDFs and Word files later; images stay out.
- GraphRAG, fine-tuning, structured extraction, hosted anything.
- A vector database. Dense search is a numpy matrix multiply over ~2,600 vectors, which is fast enough. If it is ever added: pass your own embeddings (its default embedder would replace the model being evaluated) and turn its telemetry off.

**Constraints**
- Everything runs on the laptop (MacBook Pro M2 Pro, 16 GB). No note text goes to any third party: no hosted LLM, no hosted embeddings, no cloud notebooks, no pasting notes into web tools or chats.
- Models are downloaded once, then run with `HF_HUB_OFFLINE=1`.

## 2. Privacy rules (apply to every step)

- **Data lives outside the repo**, in a private folder (currently `~/Documents/journal-data/`; the folder name is arbitrary). It holds `raw/`, `processed/`, `cache/`, `eval/questions.csv`, `last_run.csv`, `answers_last.csv`. Verify that folder is not synced to iCloud.
- **The repo holds code and scores only.** `eval/results.csv` has settings and metrics, no text, so it is safe to commit. Check `git status` before the first commit.
- **Logs and printouts show IDs, counts and scores, never note text.** Use `--chars 0` when output may be pasted anywhere.
- **Claude Code and the data folder.** Claude Code sends the files it reads to Anthropic. Keep the data folder outside any folder it is opened in, add `Read` deny rules for data paths in `.claude/settings.json` (see code.claude.com/docs/en/permissions), and run any script that touches real data yourself. Deny rules do not stop a script that opens files itself, and anything such a script prints to a session Claude Code runs goes to the API.
- **The spec itself contains no note content**, so it is safe to share with Claude Code (`@SPEC.md`).
- **HF warnings** ("unauthenticated requests") concern model-file downloads, not your text. Offline mode removes them.

## 3. Data contract

**Note** (one row per `.md` file) **[done]**

| Field | Type | Notes |
|---|---|---|
| `note_id` | str | file path as printed by `sample_notes.py` (currently starts with `raw/`; see open items); stable key used in `questions.csv` |
| `title` | str | first `# ` heading, else filename without extension |
| `text` | str | raw text, UTF-8 |
| `source` | str | absolute file path |
| `kind` | str | `quotes` if the text contains `#readingHighlights` (case-insensitive), else `personal` |
| `words` | int | whitespace word count |

Unreadable or empty files go to `rejects.csv` with the error type only.

**Chunk** (one row per piece of a note) **[done]**

| Field | Notes |
|---|---|
| `chunk_id` | `{note_id}#{index}` |
| `note_id`, `title`, `kind` | copied from the note |
| `text` | the chunk; this is what the LLM sees |
| `embed_text` | title + newline + text; this is what gets embedded and BM25-indexed |
| `n_tokens` | token count of `embed_text` with the embedder's tokenizer |

Known limitation: `kind` is per note. Commentary written inside a `#readingHighlights` note is hidden when searching `personal` only. A consistent marker on commentary (e.g. a prefix) would allow per-chunk labels later.

## 4. Architecture

```
<data>/raw/*.md
  -> ingest  -> processed/notes.parquet (+ rejects.csv)
  -> chunk   -> processed/chunks_<tokens>_<overlap>_<header>.parquet
  -> embed   -> cache/embeddings_<model>_<hash>.npy
question
  -> dense top N + BM25 top N (both masked by kind) -> RRF -> [rerank] -> top k chunks
  -> LLM (labelled passages) -> answer -> citation check
  -> [tools / agent loop]            (planned)
  -> [MCP server: search_notes, ask_notes]   (planned)
```

**Repo layout (current; split into subpackages 2026-12-07)**
```
journal-rag/
  config.yaml, pyproject.toml, uv.lock
  eval/results.csv, eval/per_question/, eval/audit/, eval/routing/   # ids and scores, no text
  examples/notes/                   # made-up vault for the quick start and tests
  src/journal_rag/
    config.py                       # shared by everything
    core/   ingest chunk embed check_embeddings search rerank router generate llm
    app/    chat web mcp_server feedback vault dayone dayone_probe (+ web_page.html, fonts/)
    evals/  prep_questions evaluate judge compare* sweep pass_at_k variant_check replay plots ... (one-off checks too)
    tags/   topics tag              # §12 side project
  tests/
```
Dependencies point one way: `app`, `evals` and `tags` import `core`; `core` imports only `config`. Run modules as `python -m journal_rag.<package>.<module>`.

**Config keys** (`config.yaml`; every run logs the ones in bold)

`data_dir`, `questions_file`, **`embed_model`**, `llm_model`, **`chunk_tokens`**, **`overlap_tokens`**, **`header_on`**, **`search_method`** (dense | bm25 | hybrid), **`bm25_stem`**, **`k_candidates`**, **`rrf_k`**, `k_final`, `prompt_version` (generation variant, a key of `generate.PROMPTS`; logged, §7 stage 5), `rare_boost` and `rare_max_df` (dense-score bonus for rare question words; logged, §7 stage 5c), `think` (answer model thinking mode; logged), `context_budget` (evaluation only; logged as a results column, not part of a configuration's identity). Planned: `rerank_on`, `include_kinds`, `agent_on`. Remove `date_filter_on` if still present. Add `rerank_on` and `k_final` to the logged keys when the reranker lands.

## 5. Components

**5.1 Ingest** (`ingest.py`) **[done]**
- Reads `.md` files, skips `Attachments/`. Title rule above. Rejects unreadable or empty files.
- Prints counts only: notes kept/rejected, words min/median/p90/max, notes ≤ 20 words, notes > 2,000 words, exact duplicate texts, notes per `kind`.
- First full run: 561 notes, 0 rejected, 0 exact duplicates; median 365 words, p90 1,813, max 10,977; 48 notes over 2,000 words holding about 45% of all words; later 569 notes (472 personal, 97 quotes) after 8 were added.
- Near-duplicates are not detected.

**5.2 Chunk** (`chunk.py`) **[done]**
- Token counts come from the embedding model's own tokenizer.
- Split on blank lines; pieces over budget fall back to lines, then sentences, then raw token slices. Pieces are packed up to `chunk_tokens` minus the title's tokens, carrying the last pieces forward as overlap.
- Title is added to `embed_text` only (capped at 100 characters). An assert checks every `embed_text` fits the model's 512-token limit.
- Output file name encodes the settings. Result at 400/50/header on: 2,611 chunks (2,034 personal, 577 quotes); tokens min/median/max 11 / 350 / 402; most chunks from one note 43; top 10 notes hold 13% of chunks.
- Observed risks: very short chunks (11 tokens) can match too easily; chunks made mostly of URLs, image embeds or table markup embed poorly.
- `--set key=value` changes chunk settings for one run without editing the config (`sweep.py` uses it). Each embedder's input limit is in `config.MODEL_MAX_TOKENS` (MiniLM: 256; others 512), and the assert uses it.
- Chunks are sized with one tokenizer whatever the embedder (`config.CHUNK_TOKENIZER`, bge-small's BERT vocabulary), so every embedder embeds exactly the same chunks and one chunk file per setting serves all of them. `embed.py` re-checks each chunk's length in the embedder's own tokens before embedding.
- Planned: URL/image-link cleanup as an experiment.

**5.3 Embed** (`embed.py`, `check_embeddings.py`) **[done]**
- `sentence-transformers`, `device="mps"`, normalized float32 vectors, batch size 32. First model: `BAAI/bge-small-en-v1.5` (384 dimensions; 2,611 vectors embedded in ~17 s).
- `PREFIXES` table holds the per-model query/document prefixes (bge: query prefix `Represent this sentence for searching relevant passages: `, none for documents). Models in the table: bge-small, bge-base, MiniLM-L6-v2, Qwen3-Embedding-0.6B and EmbeddingGemma 2 (`google/embeddinggemma-2`).
  - The last two use their own task prompts (`encode_query` / `encode_document`), and loading fails if a model has no `query` prompt. Qwen's query prompt is "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", Gemma's is "task: search result | query: ".
  - EmbeddingGemma 2 is multimodal and needs `pillow`, `sentencepiece` and `torchvision` even for text. It reports no real input limit, so the length check cannot catch anything for it; chunks are far shorter than it reads.
  - Qwen3-Embedding-4B and -8B are left out: about 8 and 16 GB at bf16 on a 16 GB laptop, and the embedder stays loaded next to the answer model. Try 4B only if 0.6B beats the small models clearly.
  
  Nomic is not added yet (needs `search_document: ` / `search_query: `, `trust_remote_code=True`, and likely an extra package).
- Cache file name includes a hash of the model name and all chunk text, so editing or adding notes forces a re-embed.
- `check_embeddings.py` checks: one vector per chunk, no NaN, unit length, stored vectors match fresh re-embedding (alignment), and self-retrieval (a sentence from a chunk as the query). Run it after every re-chunk or model change. Alignment and structure are hard checks. Self-retrieval is a plumbing check only: it scored 55% at rank 1 and 72% in the top 5 on 99 chunks (short sentences 40%, long 69%), which says little about real questions. Do not tune against it.

**5.4 Search** (`search.py`) **[done]**
- Dense: normalized vectors, dot product, `kind` mask, top `k_candidates`.
- BM25: `rank_bm25` over `embed_text`; lowercase alphanumeric tokens; optional Snowball stemming (`bm25_stem`) so "squat" matches "squats". No stopword removal yet, so common words in a question can pull in unrelated chunks.
- Fusion: reciprocal rank fusion, score = sum of `1 / (rrf_k + rank)`, `rrf_k = 60`. RRF uses ranks only, since cosine and BM25 scores are not comparable.
- `collapse=True` (default) keeps the best chunk per note, for scoring. `collapse=False` keeps every chunk, for generation, so a log-style note can contribute several chunks.
- Observation on one question (a fact stored in a table): the answer chunk ranked 12th with dense, 2nd with BM25, 5th with hybrid. That is a lead, not a result; BM25 wins when question and note share words and may lose on paraphrases.

**5.5 Rerank** (`rerank.py`) **[code written]**
- `CrossEncoder("BAAI/bge-reranker-base")`: scores each (question, chunk) pair for the top `k_candidates`, keeps `k_final`. Truncate pairs to 512 tokens.
- Tested as on/off on top of the best retrieval setup. It may interact with other settings (a reranker helps a weak retriever more than a strong one), which a one-knob-at-a-time search can miss.
- Unchecked before building: download size and per-question latency on MPS.

**5.6 Generate** (`generate.py`) **[done, prototype]**
- Ollama, `qwen3.5:4b`, temperature 0.1, `num_ctx` 8192, thinking off by default (thinking mode ran over 5 minutes and spun up the fans; leave it off unless a specific experiment needs it).
- Prompt: numbered passages; answer only from them; cite `[n]` followed by a short exact quote; reply `NOT FOUND` if the passages do not contain the answer.
- Citation check in code: every cited label exists; each citation is followed by a quote; each quote appears in that passage. A reply with `NOT FOUND` and no citations passes. A pass means no obvious fabrication, not that the answer is right.
- Observed failure modes (small sample): on one fact question, 3 passages answered correctly, 5 hedged, 8 said NOT FOUND, so more passages can hurt; wrong citation numbers; `NOT FOUND` appended to a long answer; broad "what did I do" questions answered partially and with items filed under the wrong heading.
- `--k`, `--kinds`, `--think`, `--chunk-ids` (send specific chunks, for debugging) and `--chars 0` options exist. `diagnose.py` is out of date (it assumes one chunk per note) and can be deleted.

**5.7 Evaluation** (`evaluate.py`, `sample_notes.py`, `prep_questions.py`) **[code written]**
- **Question file** (`<data>/eval/questions.csv`): `id, question, category, answer_note_ids, expected_answer, split`. `answer_note_ids` uses `;` between several notes and is empty for unanswerable questions (then `expected_answer` is empty too).
- **Categories** (4–6, by what the system must do; read from the spreadsheet by `prep_questions.py`, only `unanswerable` is reserved): `fact` (one value in one place), `pick` (pick the newest or biggest among several), `multi-note` (answer needs two or more notes), `list` (many items in one note), `opinion` (your own thoughts, in your wording), `unanswerable` (not in the notes; use near misses on topics you do write about, and grep to confirm).
- **Size and writing:** at least 30 questions, roughly 2/3 `dev` and 1/3 `holdout`; at least 10% unanswerable; at least half paraphrased away from the note's wording. Write about half from random notes (`sample_notes.py` prints random notes to your own screen), not from notes you remember. Questions written after watching the system fail are not independent tests; the three early questions used while debugging belong in `dev` and will score better than fresh ones.
- **Splits:** assigned randomly within each category by `prep_questions.py`, which also cleans and validates the file and writes `questions_clean.csv` (the original is never modified). Existing splits are never overwritten. Pin tuned questions to `dev` by hand first.
- **Retrieval metrics** (note level, top 50 candidates): recall@5 and MRR, overall and per category. Unanswerable questions are skipped here.
- **Context recall** (no model, answerable questions): are all key phrases in what generation would send? Scored two ways. `context_all`: the top `k_final` chunks, which is exactly what `generate.py` sends. `context_budget_all`: the top chunks whose `text` fits in `context_budget` tokens (config, default 1200 ≈ 150 × 8; counted with the embedder's tokenizer). Compare chunk sizes on the budget score: at equal `k_final`, 400-token chunks send about 2.7 times the text of 150-token chunks and win by volume. `context_gold` is the ceiling: the share of questions whose phrases appear in their gold notes at all.
- **Gold-context answers** (`--set gold_context=true`, logged key; answer runs only, answerable questions only): the question's gold notes replace retrieval, with the configuration's router, prompt and cleanup unchanged. Each note goes whole, or as a window of up to 2,000 tokens around its chunk nearest the question; all gold notes together get at most 5,000, split evenly (`generate.gold_passages`). `gold_cut` per reply and `gold_cut_share` per run say where a note was not sent whole. Its judged pass@1 is what the answer model reaches when handed the right notes; set against a normal run on the same answerable questions, the gap is what retrieval loses.
- **What to fill in per question.**
  - Unanswerable: `answer_note_ids`, `expected_answer` and `key_phrases` all stay empty. A reply counts as right if it declines; `judge.py` also checks that it does not slip an answer in.
  - Answerable: `answer_note_ids`, plus `key_phrases` (exact strings from the note), `expected_answer` (your reference answer, in any wording), or both.
  - List questions: a reply is right (y) only with every item of the reference, and partly right (p) with some (owner's rule, Nov 2026). So `expected_answer` holds the complete set from the notes, written as `Complete list: A, B, C`. The judge never sees the notes, so only a complete reference lets it count an extra item as wrong. A question that needs only some items says so ("name two…", or a reference "any 2 of: A, B, C, D").
  - **Judge-only** (only `expected_answer`): use it for answers the notes never state word for word, e.g. inferred ("did it get heavier?"), counted, summarised. Context recall and the phrase score skip these; recall@5 still counts them, and only `judge.py` scores the answer. A paraphrased *question* is a different thing: it tests retrieval (dense search should find the note without shared words) and can still have exact key phrases.
- **Answer stage** (`--answers`, slow, ~20 s per question): counts a reply correct if `expected_answer` appears and it is not NOT FOUND; for unanswerable questions, if it says NOT FOUND. This is an upper bound (a hedged reply that mentions the string still counts; a long reply with a trailing NOT FOUND counts on unanswerable questions). Read `answers_last.csv` yourself. Consider requiring that an unanswerable reply is essentially just NOT FOUND.
- **Reading replies** (`inspect_log.py`): builds an Inspect AI log from an answers run's files (replies, phrase score, `judge.py`'s verdicts for `judge_model` with its current prompt only, your review-sheet verdicts) for Inspect's local viewer (`inspect view`, 127.0.0.1). Nothing is generated or judged there; `judge.py` stays the only judge. `--blind` leaves every verdict out, `--sample N` picks random replies. Logs hold note text, so they go to `<data>/inspect_logs`. Your verdicts still go in the review sheet.
- **Overrides and logging:** `--set key=value` overrides config for one run. Each run appends a row to `eval/results.csv` with the logged config keys, `kinds`, git commit, split, scores, per-category recall, and a hash of the question file (add the hash column before the first real run). Per-question ranks go to `<data>/last_run.csv`.
- **Holdout** needs `--confirm-holdout`. Run it once, at the end.
- `evaluate` does not re-chunk or download models. Changing chunk size means re-running `chunk.py` first; a new embedding model needs a download (offline mode off) and a `PREFIXES` entry.

**5.8 Sweep and compare** (`sweep.py`, `compare.py`) **[code written]**
- `sweep.py KEY=v1,v2 KEY=v1,v2 ...` runs the cross product, one `evaluate` call per combination, always offline (`--dry-run` lists the runs). A model not fully in the HF cache (config, tokenizer and weights) is downloaded first, in one separate step. Checking for `config.json` alone let a crashed first load leave a half-downloaded model that every later offline run failed on. Sweep retrieval only; answer runs go through `answer_sweep.py` (§7 stage 4).
- Chunk settings can be swept: a missing chunk file, or one older than `notes.parquet`, is built with `chunk.py --set ...` first, and `evaluate` embeds on its cache miss.
- The grid is pruned before running: knobs `search.py` ignores are dropped (`bm25_stem` with dense, `rrf_k` unless hybrid), and so are the duplicates that leaves. Otherwise they appear as identical rows that `compare` reports as ties. Combinations whose chunks are longer than the embedder reads (MiniLM above ~254 tokens) are skipped.
- `sweep`, `evaluate --answers` and `judge` keep the Mac awake until they end (`caffeinate -i -w <pid>`). Closing the lid still sleeps it.
- Every run logs its index size (`n_chunks`, `embed_dim`, `chunks_mb`, `vectors_mb`, and `model_mb` for the embedder in the HF cache). `compare --sizes` shows one row per chunk settings × embed_model.
- `compare.py` prints one row per distinct configuration (latest run, latest question file), sorted by recall@5, with per-category recall and a `tie_w_best` flag from a paired bootstrap against the best configuration (95% interval of the per-question difference includes 0 = tie; needs `eval/per_question/<run_id>.csv`, which `evaluate` writes for every run). `--metric context` ranks by `context_all` within each `k_final`; `--metric budget` ranks by `context_budget_all` within each `context_budget` (use it across chunk sizes). `compare_context.py` pairs each reranked run with its no-rerank baseline.
- Every run logs speed, from Dec 2026: `search_ms` (median ms per retrieval search). Answer runs also log `answer_s` (median seconds per reply: search, router call and generation), `prompt_tokens` and `reply_tokens` (means, from Ollama's reply metadata), `reply_tok_s`, and `llm_params_b` (from `ollama show`; gemma4:e4b is 8.1B in total, 4B effective). Per-reply values go to the answers file and, as `answer_s`/`prompt_tokens`/`reply_tokens`, to the per-question file. Times depend on what else the laptop is doing, so compare runs made in one sitting. `prompt_tokens` can read low after the first reply, because Ollama does not re-count a prompt prefix still in its cache.
- Charts (transparent PNGs in `eval/plots/`, gitignored): `plot_runs.py` draws each score by run number, with stage bands and stage winners (`STAGES` and `WINNERS` in it: add a line when a stage starts or is decided), plus an HTML page. `plots.py` draws embedder size vs context recall, answer-model size vs judge accuracy, a ties chart (each configuration's gap to its stage's best, with the bootstrap interval), a question × run heatmap of judge verdicts, context recall vs tokens sent, and speed/tokens vs quality once runs have logged them.
- Commit code before a batch of runs: the log stores the commit hash but not uncommitted edits.
- Sweeps invite overfitting. Sweep within one stage, lock the winner, and treat the top row as a candidate, not a finding.

**5.9 Tools and agentic phase** **[skipped]**

Skipped by the owner (2026-12-02): neither the tools nor the agent loop will be built, and stage 5 goes straight to the holdout. Phase A's list path already exists as v3; its pick path cannot be triggered (the router finds 7% of pick questions) and dates are unreliable. The loop would add latency, context pressure and run-to-run noise, and could only show a large gain on 9 multi-note questions. The design is kept below for reference.

- **Deterministic tools** (`tools.py`), plain code with no model:
  - `search(query, kinds)`: the existing retrieval.
  - `read_note(note_id)`: whole note in original order. Targets `list` questions.
  - `grep(term, kinds)`: exact keyword scan over all notes, returning note IDs and matching lines. Targets `pick` questions.
  - `extract_numbers(term)`: numbers and dates near a keyword, as a list. Principle: code does the exact work (maximum of several values), the model does the reading.
- **Phase A, fixed pipelines (no model decisions):** for `pick`-style questions run `grep` + `extract_numbers` and give the model a short list; for `list`-style questions send the top note's chunks in order. Test against the plain pipeline per category.
- **Phase B, agent loop:** Ollama tool calling lets the model choose tools and search again. Built as a knob (`agent_on`) scored by the same harness; cap steps (e.g. 4); log tool names and arguments only; fall back to the fixed pipeline on a bad tool call or a loop. Add a few dev questions that need tools. Small models can be unreliable at tool calling and runs will vary more, so with ~20 questions only a large difference means anything. Keep it only if it helps `list` or `pick` without hurting the rest.
- **Router** (choose search method or index by question type with an LLM): optional, and only if per-category results show clearly different winners. Otherwise skip it.

**5.10 MCP server and skill** (`mcp_server.py`, `vault.py`, `dayone.py`) **[built 2026-12-06; run on the synthetic vault, a fake Day One, and the owner's real Day One journal (owner, confirmed 2026-12-07); replaces the local web page]**
- **Use case:** someone who keeps notes in Obsidian, Notion or Day One installs this and calls it from an MCP client to search their own notes. Packaged as an MCP server plus a skill (a short instruction file saying when to call the tools and how to read the results).
- **Tools (built):** `search_notes(query, k)` returns ranked passages (links cleaned, as the answer model gets them) with note id, title and score; `read_note(note_id)` returns one whole note (indexed ids only, 40,000 characters at most); `ask_notes(question)` returns the answer, the citation-check status and the note behind each passage number. The skill is the server's `instructions` text, which MCP clients pass to their model.
- **Transport:** stdio, a local process the client starts. No network listener, no external scripts, fonts or analytics. Load the models once, on the first tool call (nothing may print to stdout before the server takes it over). Do not store questions by default. Logs keep ids, counts and scores only (§2).
- **Privacy, decided (2026-12-02): local-only client.** The server is meant for an MCP client whose model also runs on the user's machine, so no note text leaves it. A hosted client (Claude, ChatGPT) would receive every passage or answer a tool returns, which breaks §1's constraint, so the skill and README say it is not supported and the server does not try to detect it. The tools may return passages freely (the local client reads them), but logs still keep ids, counts and scores only (§2). Consequence for the eval: the client's own model now writes some answers, so `ask_notes` (e4b with the v3 router) stays the measured path and `search_notes` is judged on context recall only. Open: which local client to test against (one that speaks MCP over stdio and runs an Ollama model).
- **Sources:** the pipeline reads a folder of `.md` files. Obsidian vaults already are one. Notion's markdown export and Day One's export (JSON or markdown) need a small converter into that folder, and each has its own title and date conventions and attachment folders (§1, §10 item 4). Config: a `notes_dir` path and nothing else per user; the models and index stay local.
- **Evaluation:** the retrieval and answer locks of §7 were made on one person's journal. Before anyone else's notes are searched, run the same harness on a second, synthetic set, and treat the locks as defaults, not guarantees. Report latency (cold start, then per call) and memory beside quality (§9).
- **Index, decided (2026-12-06):** one vault per server process (a client can start several). Every tool call first compares each file's modified time and size with the saved index and re-chunks and re-embeds only the notes that changed; removed notes are dropped. A change to the embedder or chunk settings rebuilds it all. The index lives outside the vault (`~/.cache/journal-rag/<vault>-<hash>`, owner-only) so it is never synced with the notes; `--build` makes the first one ahead of time. Note ids are paths relative to the vault (§10 item 1). Dot-folders (`.obsidian`, `.trash`) and `Attachments` are skipped.
- **Synthetic vault** (`examples/notes`, 12 made-up notes, one of them empty, 2026-12-06): over real stdio, the embedder loads in 0.6 s, the first index takes 1.7 s, search 1.3 s on the first call. `ask_notes` takes 26 s on the first call (e4b loading) and 5 s after. The harness check of the locks on a synthetic question set was not done (§10 item 5).
- **Day One, decided (2026-12-06): read through Day One's own MCP server, no export or converter** (`dayone.py`). `dayone_probe.py` (field names, counts and timings only) found on the owner's Day One: `get_entries` with no query pages newest first by `offset`, 50 per call; each entry has a unique `id`, the full text in `body`, `date` (UTC), `timeZone` and `userEditDate`; 436 entries in 2 journals fetched in 0.4 s (15 calls). So every sync fetches everything (at most every 30 s) and re-embeds only entries whose text hash changed; deleted entries drop out. Title = local date plus the first-line heading. If Day One cannot be read (locked, MCP off), the saved index answers and results carry a warning. Only `get_entries` is called, never `create_entry` or `update_entry`.
- **Dates and `mentions_by_date`, decided (2026-12-06), a narrow exception to §1's "dates out of scope":** the owner's first oterm question ("when was the last time I saw <person>?") found the right entries, but the client asked which date was meant, and relevance ranking can miss the newest mention anyway. Chunks now carry the note's date (Day One: the entry's local date; folder: a YYYY-MM-DD in the path or title, else undated). `mentions_by_date(words, oldest_first, k)` returns notes holding ANY of the words (stemmed, question words dropped), sorted by date, each with its matched words; with no match it falls back to meaning. Not evaluated: the question set has no date questions. The instructions tell the client the first result answers "last time". Changed the same day: when some notes hold EVERY word, only those are returned (with a count of the others), since with partial matches listed too e4b reported the "gallery"-only entries and missed the one Riverside Gallery entry. Then, the same day, **two kinds of question** (owner's framing): without a date in mind, the locked pipeline as evaluated (`ask_notes(question)`); with a date in mind, one step before the locked pipeline: `ask_notes(question, day=...)` keeps only the notes dated on that day or span (parsed from "Sunday, March 15th", "3/15" or ISO; no year = the most recent), and `ask_notes(question, mention=..., first=...)` (later replaced by `last_time_of` / `first_time_of`, see Routing below) keeps only the newest (oldest) note holding the words (`mentions_by_date`'s matching); retrieval and the v9 answer then run within those notes. One call, not a chain, so the small chat model need not pass ids between tools. Within a few notes the rare-word boost switches itself off (no word is in at most 1% of so few chunks); a typical entry fits whole in k_final 10. The instructions send every question to `ask_notes`; `mentions_by_date` remains only to list or count dates; `notes_on_date` (added earlier that day) was removed. Relative dates ("yesterday", "this past week", "last weekend", "last Tuesday", "N days ago", "last month") are read on the server from the user's words (`relative_span`), so the chat model never does date arithmetic; `ask_notes`' description states today's date (set at server start). **Terminal chat, decided (2026-12-06):** in oterm, e4b still answered some questions ("what happened on <name>'s birthday", "how much can I <lift>") with "not in your notes" and no tool call, even after the instruction fix; whether it searched depended on wording (a made-up "how much weight can I deadlift": 0/3 fresh, 3/3 after two turns). Neither oterm nor Ollama can require a tool call. `chat.py` calls the pipeline in code for every question: dates by rules (`find_day`), then, only when a cue word (last/first/how often) is present, a local model names the target in JSON forced by a schema, and a kind with no matching cue word is not believed. `tool_route_eval --chat`: 52/52 for e4b and lfm3 (rules written knowing those questions). The MCP server stays for other clients. **Routing model (2026-12-06):** the chat model only routes (picks the tool and its arguments); `ask_notes`' locked pipeline writes answers. `tool_route_eval.py` scores the first tool call on 44 made-up questions by what the server would do with it. Offering every tool, e4b sent plain questions to `search_notes` (35/44); the server now offers only `ask_notes` and `mentions_by_date` by default (`--tools all` for the rest), and e4b routes 44/44 (instructions were fixed against these same questions, so flattering). lfm3:1.7b: 38/44, weak on "first time" (1/4); with thinking 28/44 and 9 s; qwen2.5:1.5b 3/44. Kept: gemma4-notes as chat model (one copy serves both jobs); `ollama/lfm3-notes.Modelfile` exists as an alternative. `mention`+`first` became `last_time_of`/`first_time_of` (e4b last+first 7/10 -> 10/10), and that day's entries are all kept, since one date can have several. A `day` that is neither (an event: "Sam's birthday") searches all notes instead of failing: the chat model once passed an event as `day`, the parser's error came back as "please give the date", and the locked pipeline never ran. Not evaluated: the question set has no date questions. Before, "when" questions went to `mentions_by_date` and the chat model answered from its results itself, outside the evaluated pipeline.
- **Client, oterm (2026-12-06):** no defaults for tools or context, and no context field. `ollama/gemma4-notes.Modelfile` set temperature 0.1 and num_ctx 8192 on e4b (removed 2026-12-07); `--answer-model` still lets `ask_notes` use the client's model name, so one copy is loaded. macOS Terminal cannot copy from oterm (OSC 52); turn off View > Allow Mouse Reporting to select. oterm (via pydantic-ai) drops a server that takes over 5 s to start and only logs it (Ctrl+L): server startup must not import torch (it took 5.6-8.7 s through `vault` importing `search`; now 0.7 s, guarded by a test). Models load on the first tool call instead. oterm never passes the server's `instructions` to its model (pydantic-ai `include_instructions` is off), so the Modelfile carried them as `SYSTEM` (removed 2026-12-07; a client that drops `instructions` needs them in its own system prompt); without them e4b answered a museum's acronym from general knowledge with no tool call.
- **Client and tool calling: what was tested, in order (2026-12-06).** Summary of the bullets around this one.
  1. *oterm as the client.* Picked because §5.10 required a client whose model runs locally, and oterm is a terminal MCP client for Ollama. Not tested first: whether a small local model calls tools reliably. Problems found in use: server startup over oterm's 5 s limit (fixed, 0.7 s); oterm drops MCP `instructions` (moved into the Modelfile's `SYSTEM`, since removed); the chat model routed "when" questions to the unevaluated keyword tool and answered from it itself, outside the locked pipeline.
  2. *Routing to the locked pipeline.* Every question to `ask_notes`; a date step before the pipeline (`day`, `last_time_of`, `first_time_of`), dates read on the server, today's date in the tool description.
  3. *Choosing the routing model* (`tool_route_eval.py`, made-up questions scored by what the server would do with the first tool call): qwen2.5:1.5b 3/44 (rarely calls a tool); lfm3:1.7b 32/44 at 0.4 s, 28/44 with thinking at 8.9 s; gemma4:e4b 32/44. Offering only two tools: e4b 44/44, lfm3 38/44 (weak on "first time"). e4b kept.
  4. *The model skipping the tool.* In real use e4b still answered some questions ("what happened on <name>'s birthday", "how much can I <lift>") with "not in your notes" without searching. An instruction fix raised held-out tool calls from 5/16 to 16/16, but in oterm it kept happening, depending on wording (0/3 vs 3/3 for the same question with and without earlier turns). Neither oterm nor Ollama can require a tool call.
  5. *Decision: the terminal chat (`chat.py`).* The pipeline is called in code for every question; dates by rules; a model only names the target of last/first/how-often questions, in JSON forced by a schema. `tool_route_eval --chat` 52/52 for e4b and lfm3 (rules written knowing those questions); owner's check on the journal: answers right apart from minor answer-model slips, citations all right. oterm and the MCP server remain for other clients. Each reply shows its steps (route and why, search scope, answer model, citation check, tokens), since seeing the tool calls in oterm was useful.
  6. *Forced tool choice, checked (2026-12-06).* Harness APIs have it (OpenAI-style `tool_choice: "required"` or a named tool), but Ollama ignores it: on its OpenAI-compatible route, naming `mentions_by_date` still gave `ask_notes` 3/3, and `"none"` still called a tool. So no MCP client on Ollama could have forced the call; calling the pipeline in code (`chat.py`) is the guardrail. A browser page on localhost (`web.py`, stdlib server, 127.0.0.1 only, Host and Origin checked, JSON only, nothing loaded from the internet, no log) shows the same replies as the terminal chat.
  7. *Steps shown live, and three steps around the locked pipeline (2026-12-06),* from two owner questions with good retrieval but bad answers. (a) "When did I go <activity>?" was answered with the entry's own "today" instead of its date although every passage was from the dated entry: "when" questions now search the notes naming the target and list their dates and titles from the index under the answer. (b) "<person> called me some time in <year>; what was the call about?" got NOT FOUND although the note titled for the call ranked 4th: a NOT FOUND now gets a second look, the 4 best-matching notes searched again on their own (more of each reaches the answer model); and "in <year>" / "in <month>" limit the search to that period (undated notes included). (c) citations like "[6, 2]" count as citing both. The web page streams each step (JSON lines) as it happens. None of the three is evaluated on the question set; `tool_route_eval --chat` 52/52 for e4b. The chat has no memory of earlier questions yet.
  8. *Ratings on the web page (2026-12-06).* Each answer has quick buttons: answer good / partial / wrong, citations right / partly / wrong / none shown, an optional reason (a fixed list, `feedback.REASONS`) and an optional private note. Opt-in per answer, the one exception to "no log": a rating appends the rated answer (question, answer, steps, sources, a text-free trace, models, commit) to `<index dir>/feedback.jsonl` (0600). `feedback.py` prints counts and writes a text-free export (ratings, reasons, route kinds, counts, tokens, timings) that may be shared for failure analysis (§2); the full log never is.
  8. *Follow-ups (2026-12-06).* With earlier turns, the router model rewrites the question to stand alone (JSON forced by a schema), shown as a step; routing and the locked pipeline see only the rewritten question. History is kept by the client (the tab; `/new` in the terminal), last 3 turns, 800 characters each; each turn remembers its answer plus the notes searched and their dates, since answers often have none (without them the rewrite made up a year for "that day"). The rewrite may add a date only when the follow-up points at one: copying "in February" from an answer had narrowed the next search to one February. Checked on the example notes; not evaluated.
  9. *Counting by title (2026-12-06).* "How many dates did I go on with <person>?" went to the pipeline (no "how many times" cue), which cannot count entries; the owner expected the entries titled for a date with that person. Any "how many" is now a possible count (the router model rejects quantities: "how many kg"), with the target keeping the kind of event ("dates with Sam"); notes whose titles hold every target word are counted and listed with dates, else notes mentioning the words in their text. No answer model. `tool_route_eval --chat` 54/54 (two questions added).
  10. *Yes/no questions and title-only entries (2026-12-06).* An entry with only a title is indexed (its heading stays in its text: one short passage), and search ranked it first for "did I hang out with <person> in November?", but the locked prompt answers only what passages say, with a quote, and a bare title does not say it: NOT FOUND, also on the second look. Expected from the prompt, not a retrieval miss. Now "did/have/was I ..." is a kind (`did`), and when/count/did combine with a date in the question: the notes in that period naming the target are searched, and listed with dates and titles under the answer; a NOT FOUND over them becomes "the passages do not say it in so many words" plus the list; none in the period lists the other times it is named. `tool_route_eval --chat` 58/58 (4 did questions added; all routed as did with the right dates).
- **Cost per task (2026-12-06).** All local: API cost $0. Measured on the 11 example notes (gemma4-notes, M2 Pro): per question 788 prompt + 30 reply tokens (router 91, only for last/first/how-often), 5.6 s; about 47 mWh, $0.000008 of electricity at an assumed 30 W and $0.17/kWh (power assumed, not measured). Journal entries are longer, so prompts are larger there; the chat prints the same summary at exit (`cost_summary`).
- **Closed (2026-12-07, §10 item 5):** no other local client tested and no Notion converter. (The first real Day One build is done: the owner uses the chat on their Day One journal, confirmed 2026-12-07.)

## 7. Experiment protocol

Redone on the new dev set (Nov 2026). The earlier locks (dense, bge-small, 150 tokens, no reranker; README timeline) were made on 42 answerable questions with recall@5 saturated at 97.6%. Treat them as the starting config, not as results.

**Why top-down.** The knobs sit in three layers, and changing a layer invalidates everything tuned below it:

1. **Index** (`chunk_tokens`, `embed_model`; secondary: `overlap_tokens`, `header_on`). Decides which chunks exist and what their vectors are. A reranker or search method tuned on 150-token chunks has to be re-tuned if the index changes to 400. This is the costliest layer to change: re-chunk plus re-embed.
2. **Ranking** (`search_method`, `bm25_stem`, `rrf_k`, `rerank_on`, `k_candidates`). Only re-orders what the index holds, and runs take seconds to a minute.
3. **Budget and generation** (`k_final`, LLM, prompt). How much context the model gets and who reads it. Context recall rises with `k_final` every time; only the answer model pushes back (the 4B model got worse with more passages, §5.6), so no retrieval metric can choose it.

So tune upstream first. Grid within a stage (knobs in one stage interact, e.g. chunk size × embedder), lock the winner in `config.yaml`, and commit before the next stage. A re-check at the end of retrieval catches interaction across stages (a reranker helps a weak index more than a strong one, §5.5).

**Metrics.** recall@5 and MRR are secondary: saturated on the old set. Retrieval is judged by context recall:
- Stage 1 compares chunk sizes, so it uses the budget score (`compare --metric budget`). At equal `k_final`, bigger chunks win by sending more text.
- From stage 2 on, chunk size is fixed: set `k_final ≈ context_budget / chunk_tokens` and use `context_all` (`compare --metric context`, `compare_context`).

"Excellent" is measured against the ceiling `context_gold`, not 100%: a question whose phrases are not in its gold notes cannot pass whatever retrieval does.

**Ties.** About 100 answerable dev questions, so one question is one point, and differences under about 5 points will usually be ties. On a tie keep the simpler or cheaper option: the smaller model, dense over hybrid, no reranker, fewer chunks. The top row of a sweep is a candidate, not a finding.

| Stage | Run (dev; previous stage locked) | Decides | Read with |
|---|---|---|---|
| 0 | `evaluate` on the current config, and once with `--set k_final=50` | ceiling (`context_gold`) and re-ranking headroom | the printout |
| 1 | `sweep chunk_tokens=150,250,400 embed_model=<bge-small>,<bge-base>,<MiniLM>,<Qwen3-Embedding-0.6B>,<EmbeddingGemma 2> search_method=dense rerank_on=false` (MiniLM×400 is skipped) | index | `compare --metric budget` |
| 2 | `sweep chunk_tokens=150,250 search_method=dense,bm25,hybrid bm25_stem=true,false` (10 runs after pruning); optional `kinds=all,personal`, and `rrf_k=20,60` if hybrid wins | search | `compare --metric budget` (two chunk sizes still in play), also `--source human` |
| 3 | `sweep rerank_on=false,true k_candidates=20,30,50` | reranker, pool size | `compare_context` |
| 3b | the stage-1 runner-up with the stage 2–3 winners | interaction check | `compare --metric context` |
| 4 | `--answers` on `chunk_tokens` 150/250 × budget ~1,200/~2,400 tokens (`k_final` derived) × answer-model candidates | chunk size, `k_final`, LLM | `compare --metric judge`, hand review |
| 5 | prompt, passage order, URL cleanup | generation | judge, hand review |
| 6 | tools, then agent (§5.9): **skipped** (2026-12-02) | | |
| 7 | holdout, once, on the final one or two configurations: 5 answer runs each (`pass_at_k --split holdout --confirm-holdout`) | | pass@j, pass^j |

Stage 4 chooses the chunk size, the budget and the answer model together, because all three change what the model reads and may depend on who reads it. Context recall does not depend on the LLM, so retrieval is locked first, but the 4B model got worse with more passages (§5.6) and a bigger one may not. Chunk size decides how the budget is split (~8 short passages or ~5 long ones). `k_final` decides how big the budget is.
- `k_final` is derived from the budget, not swept on its own: 10 and 20 at 150 tokens, 6 and 12 at 250, the chunks that fit each budget on average (`budget_chunks`). Chunks run shorter than `chunk_tokens` (~120 and ~200 tokens), so `budget / chunk_tokens` undercounts. Sweeping `k_final=10,20` at both sizes would give 250-token chunks ~1.7× the budget.
- Candidates: `qwen3.5:4b`, `qwen3.5:9b`, `gemma4:e4b`, so 12 answer runs plus a judge pass on each, run by `answer_sweep.py` (`--dry-run` shows each run's state). It runs `evaluate --answers` and then `judge.py` per run, skips runs already answered and judged on the current question file, resumes a stopped one, and unloads Ollama's models before each answer run. Re-running it continues where it stopped.
- `gemma4:e4b` shares a family with the judge (`gemma4:12b`), so the judge may favour its style. If it wins or ties for the lead, hand-review a sample of its replies against the runner-up's before locking it.
- Read the marginals (chunk size, budget, model) before the top cell: with 8–12 cells the top one is likelier to be noise. On a tie keep the smaller model, the smaller budget, and 150 tokens (the current index).

**Results so far (new dev set, question file `66bff9841eb1`: 90 questions, 79 answerable, 42 of those human-written).**
- **Stage 0** (bge-small, 150 tokens, dense):
  - recall@5 96.2% (saturated, as expected);
  - context recall at 8 chunks 73.4%, within the 1,200-token budget 77.2%, at 50 chunks 91.1%;
  - ceiling (`context_gold`) 97.5%.
  
  Of the 19 questions short of the ceiling at 8 chunks, 5 never reach the 50 candidates and 14 are in them but ranked below the top 8. Most of the ranking misses are list and multi-note questions. LLM-written questions are easier: 81% against 67% at 8 chunks.
- **Stage 1** (5 embedders × 150/250/400 tokens, 14 runs; `compare --metric budget`):
  - **Overall:** no embedder wins. The top ~10 configurations tie, and only bge-base at 250 and 400, MiniLM at 250 and Qwen at 400 are significantly worse.
  - **Size:** Qwen3-Embedding-0.6B and EmbeddingGemma 2 (9–11× bge-small's size, 5–11 minutes to embed) buy nothing measurable.
  - **Source:** on the human-written questions (`--source human`) bge-small at 250 ranks first (76.2%) and bge-small at 150 ninth (69.0%), while bge-base at 150 leads overall mainly through the LLM-written questions. All of these differences are ties.
  
  **Decision:** lock bge-small (cheapest, never significantly behind on any question source). Carry two chunk-size finalists, 150 and 250, through stages 2–3, and let stage 4 choose between them: they change what the answer model reads (~10 short passages against ~6 longer ones). While two chunk sizes are in play, rank with `--metric budget`.
- **Stage 2** (bge-small; 150/250 tokens × dense/BM25/hybrid × stemming, 10 runs; `compare --metric budget`; paired bootstrap of each method against dense at the same chunk size):
  - **Overall:** hybrid ties dense, never beating it (150: 73.4 against 77.2; 250: 73.4–77.2 against 78.5). It raises MRR at 150 (0.856 against 0.833) without raising context recall. BM25 alone is significantly worse (−13 to −14 points).
  - **Source:** on human-written questions hybrid is worse. At 150 it loses 9.5 points (CI +2.4 to +19.0; better on 0 questions, worse on 4), and at 250 it loses 9.5–11.9 points, at the edge of significance. On LLM-written questions hybrid is 3–8 points better, a tie. That fits the §5.4 lead: BM25 helps when the question reuses the note's words, as LLM-written questions do, and hurts on paraphrases, as yours are.
  - **Stemming:** helps BM25 alone (budget +3.8 at 150, +8.9 at 250) and makes no difference inside hybrid.
  
  **Decision:** lock `search_method: dense` (already the config). `bm25_stem` stays true but is unused. Skip the `rrf_k` sweep, since hybrid did not win. Both chunk sizes go on to stage 3.
- **Stage 3** (bge-small, dense; 150/250 tokens × reranker off/on × `k_candidates` 20/30/50, 12 runs; budget score, paired bootstrap of each reranked run against the no-reranker run at the same chunk size):
  - **Without the reranker** `k_candidates` changes nothing measurable (identical scores; MRR differs in the third decimal).
  - **150 tokens:** the reranker ties. Overall it gains +3.8, +1.3 and +1.3 at pools 20, 30 and 50, all with CIs that include 0. On human-written questions it gains +7.1 at pool 20 (CI 0.0 to +16.7; 3 questions gained, 0 lost). The gain shrinks as the pool grows and is 0 at 50.
  - **250 tokens:** the reranker hurts. Overall it loses 7.6, 6.3 and 2.5 points at pools 20, 30 and 50. On human-written questions it loses 14.3 at pool 20 (CI −26.2 to −2.4, significant), 11.9 at 30 and 9.5 at 50. It pushes answer chunks out of the ~6 that fit the budget, often to just below them: the 8-chunk score drops less.
  - **Shape:** a reranker that really helps should hold up as the pool grows, since it has more to rescue. Here the only gain is at the smallest pool, at one chunk size, and it is the best of six reranked cells. That reads as noise or a poor fit (`bge-reranker-base`, trained on short web passages), not a finding. The October result on the old set was also "off".
  
  **Decision:** keep `rerank_on: false` and `k_candidates: 50` (both already the config). No reranked configuration beats its baseline, and on a tie the simpler setup wins, which also avoids a second model in memory next to the answer model. Stage 3b (the stage-1 runner-up with the stage 2–3 winners) is moot: stages 2 and 3 kept stage 1's settings, so the stage-1 rows already are that check. Chunk size (150 or 250) goes to stage 4.

**Answer scoring before stage 4** (`judge.py`, code written). Stages 4–5 choose by answer quality, so the scorer must be trusted first. The phrase scorer is a lower bound that fails reworded answers (48% automatic against 60% by hand on 50 replies, README §7). Its bias also differs by model, since a terse, paraphrasing model loses more than a verbose one, which would distort an LLM comparison. How the judge works:
- Local only (Ollama, §2): cloud-tagged and remote models are refused.
- Reads the question, `expected_answer` (the free-form reference), the key phrases if any, and the reply, never the notes. Returns y/p/n plus a failure type, like the hand review.
- `judge_model` in config (default `gemma4:12b`) must not be one of the answer models being compared, to avoid self-preference. Using it as judge rules it out as a stage-4 candidate.
- Runs as a separate pass over `answers/<run_id>.csv`, or over a review sheet for older runs. Answer models still in memory are unloaded first, so only one model is resident.
- Writes `judge_verdict`/`judge_ok` to the per-question file and `judge_acc` to `results.csv`, so `compare --metric judge` ranks answer runs with the same paired bootstrap.
- Validate it before use with `review_answers summary --run <reviewed run>`. It should agree on nearly all clear cases and almost never mark y a reply you marked n.
- First validation (gemma4:12b, run `20261017T222108`, 50 replies). Of 21 disagreements:
  - the judge was right on 9;
  - it gave credit to 2 plain NOT FOUND replies (now decided in code instead);
  - it called 2 partly right replies n;
  - 2 more were judge errors;
  - 3 were stale (the question had been edited since the review) and 3 were ambiguous.
  
  So it is used as a right / not-right grader only (`judge_acc`); its p/n split and failure types are not used for decisions. `review_answers judge-check` puts you, the judge and the phrase score side by side, records who is right per disagreement, and reports whether triage (review only where judge and phrase score disagree) is needed.
- Result after the NOT FOUND rule, scored against the owner's final verdicts on 48 replies (2 stale left out):
  - judge alone: right 100%, 0 false passes, 0 false fails;
  - phrase score alone: right 92%, 3 false passes, 1 false fail;
  - triage: no better than the judge alone, at the cost of 4 extra reviews.
  
  **Decision: the judge alone, no triage.** Two caveats. The owner sided with the judge on 11 of 17 disagreements after reading its reasons, so 100% is optimistic. And two of its verdicts changed between runs at temperature 0. Both were checked on the first new-dev-set answer run (below).
- **Blind check** (run `20261126T223101`: qwen3.5:4b, 150 tokens, `k_final` 10). All 90 replies were reviewed in Inspect's viewer (`inspect_log --blind`) before the judge ran, and the run was then judged twice.
  - Repeatability: a second judge pass changed 0 of 90 verdicts.
  - Before reading the judge's reasons: the judge gave y to 39% of replies against the owner's 56%, and the two agreed on right / not right for 81% (73 of 90). Never judge y where the owner said n; one judge y where the owner said p. 16 replies the owner passed were failed by the judge, mostly list and multi-note (exact agreement 40% and 44% there).
  - After `judge-check` on the 17 right / not-right disagreements (owner 8, judge 5, neither 2 with a corrected verdict, unsure 3), against the owner's final verdicts on 77 replies:
    - judge alone: right 91%, 1 false pass, 6 false fails (up to 8 if the 2 unsure go to the owner);
    - phrase score alone: right 84%, 3 false passes, 9 false fails;
    - triage: right 94%, at 9 reviews per run.
  
  **Decision: still the judge alone, no triage, no prompt change.** Its errors run one way (strict), so `judge_acc` reads a few points low on every run, which leaves the ranking stage 4 needs intact. Triage would add ~3 points for ~100 reviews over 12 runs, under the ~5-point tie threshold. Open risk: the strictness falls unevenly by model (e.g. on list answers, favouring models that write fuller lists). The blind checks of 15–20 replies on the other answer models test that, `gemma4:e4b` first (same family as the judge).
- **The owner's judge-check notes** pointed to one cause. 7 of 13 asked whether a reply needs every item of a list reference (the owner had passed some partial lists, the judge had not), and 6 said a reply invented items or the reference was incomplete. The list rule is now all items = y, partial = p (§5.7), the judge's rubric already. Some of the judge's false fails above are therefore partial lists it graded by that rule.
  
  **Reference fix before the rest of stage 4:** every list question, dev and holdout, gets a complete reference written from the notes alone, without looking at any reply or score (`expected_answer` only; `key_phrases` stay as they are, since they drove stages 1–3). Completing a reference makes the question harder for every run, so it favours none. The question hash changes, so all 12 stage-4 runs, run 1 included, are scored on the fixed file.
- **Stage 4** (question file `bfb1c426b2a5`; qwen3.5:4b, qwen3.5:9b, gemma4:e4b × 150:10, 150:20, 250:6, 250:12, 12 runs; judged by gemma4:12b; `compare --metric judge`):
  - **Chunk size and budget:** no difference (pooled +0.6 and +0.9 points, both intervals include 0).
  - **Model (judge_acc, mean of 4 runs):** gemma4:e4b 50.3%, qwen3.5:9b 46.7%, qwen3.5:4b 43.3%. e4b leads but ties 9b, and it shares the judge's family, so the tie went to a hand review.
  - **Hand tie-break** at 150:10 (`20261127T174048` e4b, `20261127T235642` 9b): the 17 questions where the judge's verdicts for the two models differ (judge: e4b y on 11, 9b on 6, i.e. e4b's whole +5), reviewed by hand on both runs, then `judge-check`.
    - Owner y: e4b 10 of 15 settled, 9b 4 of 15. On the 13 settled for both, e4b alone is right on 7, 9b alone on 3 (both y 1, neither 2). The 4 unsettled (e4b q105 q130, 9b q20 q89) can only widen it: on e4b's two, 9b is not y; on 9b's two, e4b is y. Hand margin +4 to +8 of 90, against the judge's +5.
    - No sign of family favour: judge false passes 2 on each model, false fails 1 on e4b, 0 on 9b. 7 to 3 alone is not significant (sign test p ≈ 0.34); it agrees with the judge's lead over all 4 cells.
    - The judge's 4 false passes here (1 in 90 on the blind check) and triage's 93% do not reopen triage: these questions were picked for disagreement, so they are the borderline ones.

  **Decision:** gemma4:e4b, 150 tokens, `k_final` 10 (on the chunk and budget ties, the current index and the smaller budget). Stage 5 starts from it.
- **Stage 5 plan** (generation; baseline is the stage-4 winner run `20261127T174048`, `prompt_version` v1, judge 50.0%):
  - **Where the room is:** 61 of 79 answerable questions have every key phrase in the 10 passages, but only 32 of those are judged y. The other 29 (17 p, 12 n; list 7, fact 7, opinion 6, pick 5, multi-note 4) had the answer in front of the model. Only 18 lack it in context. So the prompt and the passages are where the points are, mostly partly right replies.
  - **Mechanics:** each variant is a new `prompt_version` in `generate.PROMPTS` (system prompt, passage layout, text cleanup), logged like any config key so `compare --metric judge` keeps it apart from v1. A version is never edited once run. One run: `evaluate --answers --set prompt_version=vN`, then `judge --run <id>`, ~13 minutes.
  - **Variants, in this order, each one change against the current best:**
    1. **Complete answers (v2):** rule 1's 25-word cap fights the list rule (all items = y; the KB:LIMIT in `generate.py`). Allow a list, ask for every item the passages state and none they do not (the invented items found in the owner's review). Written (`generate.SYSTEM_V2`): the 25-word cap stays for one-answer questions; lists and answers that need several passages get every item, one per line, each cited. Watch `truncated` (token cap 1,024).
     - **Result** (run `20261128T120212`, e4b 150:10, against v1 `20261127T174048`): judge 51.1% against 50.0%, a tie (+1.1, CI −8.9 to +10.0). y gained on 6 (q105 q106 q46 opinion, q24 q29 list, q52 pick), lost on 5 (q125 fact, q128 opinion, q20 q78 list, q62 pick); list stays 8 y, multi-note 2.
     - The phrase score rose 43.3% → 57.8% (15 questions gained, 2 lost), but the judge passes only 7 of the 15. Replies with every key phrase that the judge calls not right went from 3 to 14. Longer lists collect phrases whatever else they add, so either v2 pads lists with items not in the notes or the judge is strict on long lists (it was on lists in the blind check).
     - Citation checks passed fell 73.3% → 55.6%: more quotes per reply, or invented items.
     - **Hand check** (20 v2 replies: the 11 where judge y changed, the 14 phrase-y / judge-not-y, overlapping; plus 3 carried from v1; `judge-check` with who_is_right on the 7 right / not right disagreements):
       - Judge alone right on 89% of 18 settled, 0 false passes, 2 false fails (q62 q85). Phrase score 56%, 7 false passes (q20 q21 q50 q78 q125 q127 q130), 1 false fail. 5 left out as "both" (q10 q40 q93 q128 q132).
       - So v2's phrase gains are mostly padding: of the 14 phrase-y / judge-not-y replies, the owner agreed with the judge on 7 and passed 2. The phrase score rewards length and is not used to compare prompts.
       - v2 against v1 on the 12 questions where they differ (owner's verdicts where both exist, else v1's judge verdict): v2 better on 5 (q24 q46; q29 q52 q85 against v1's judge), v1 better on 3 (q125 q20; q78 against v1's judge), same on 2 (q106 both y by hand, the judge's v1 n was a false fail; q62), unsettled 2 (q105 v1, q128 v2). v2 ahead by 1 to 3 of 90: a tie.

     **Decision: keep v1.** A tie keeps the simpler prompt, and v2 also loses 18 points of citation checks and pads lists. A tighter v3 would be one more prompt for every type, the trade v2 showed; per-type prompts belong to routing (stage 5b). Next: `route_check` before the passage-order variant, since a pick path would carry passage order.
    2. **Passage order:** best passage last, nearest the question. Written as `prompt_version` v4: v3 with the passages printed worst first, each keeping its number, so the system prompts and citation check are unchanged. It reorders every question, not only lists. Compare with the v3 run under the rare-word boost, `20261202T163434`. (Grouping by note in date order is dropped: dates are not reliable, see Pick below.)
       - **Result** (e4b 150:10, boost 0.05 / 0.01, two pairs of runs, `compare_runs`): v3 `20261202T163434` against v4 `20261202T165316`, judge 55.6% against 58.9% (+3.3, CI −4.4 to +11.1); repeat, `20261202T205602` against `T211216`, 52.2% against 55.6% (+3.3, CI −5.6 to +12.2). Each pair is a tie. Phrase score 54.4 / 54.4 and 52.2 / 55.6; citation checks 55.6 → 62.2 and 56.7 → 61.1.
       - The same way in both pairs: gained q30 q35 q42 q65 q84 q89, lost q82 q111 q127 q132 (net +2). The rest of each +3 changed between pairs. The same config also moved 3.3 points between its two runs, for v3 and for v4.
       - **Decision: lock v4.** A rule set after the first pair and before the second: switch if v4 is ahead again, else keep v3. It was. This is an exception to "a tie keeps the simpler prompt": v4 costs no time or memory over v3. Not hand-checked. The repeat covers run-to-run noise, not question sampling; the holdout does that.
    3. **URL and image-link cleanup** in the text sent to the model only, so the index and stages 1–3 stay valid. Of 7,654 chunks, 398 (5.2%) have image links (1.4% of all characters) and 1,722 (22.5%) have web addresses (6.3%). Written as `prompt_version` v5: v4 plus `generate.clean_links` (image links removed, markdown links cut to their text, bare addresses to the site name). Rule set before the run: keep v5 only if it scores above both v4 runs (`20261202T165316` 58.9%, `T211216` 55.6%), since it adds code and loses the full address of a link.
       - **Result** (run `20261202T213142` against v4 `T165316`, `compare_runs`): judge 60.0% against 58.9% (+1.1, CI −3.3 to +5.6), a tie; against the other v4 run (55.6%) it is 4 questions higher. Gained q32 q117 (multi-note), q120 (list); lost q89 q94 (list). Phrase score 54.4% both; citation checks 62.2% → 66.7%. The results log tags the run's commit as the one before the v5 code, which was committed after the run, unchanged.
       - **Decision: lock v5** by the rule above, by a margin of one question. Not hand-checked. This closes stage 5; next is the holdout (stage 7).
    4. **Neighbour chunks, considered as v6, not built** (`neighbour_check.py`: search only, dev, routes from the v5 run). Rule set before the run: build v6 only if, on questions not routed to list, a ±1 window or merged neighbours nets +3 questions of context recall at today's budget, or the ±1 window beats the plain top 20 by 3 at twice the budget.
       - Repeats: 85 of 90 questions have consecutive chunks of one note among the 10 sent (2.9 pairs, 7.2 of 10 chunks share a note); merging them frees 6.2% of the tokens; 2 chunks are exact copies.
       - Context recall, not routed to list (53): top 10 chunks 83.0%, merged 83.0%, ±1 window 84.9% (+q13 q15, −q10); at twice the budget top chunks 86.8%, ±1 window 88.7% (+q13 over it). On list-routed questions the window drops 73.1% → 57.7%, though v6 would not touch those.
       - **Decision: no v6.** Neither test met. With the answer in context for ~80% of questions and judged right for ~60%, what is left is generation, not what is sent.
    5. **The answer model as a re-ranker, considered, not built** (`rerank_check.py`: `gemma4:e4b` grades each of the top 30 chunks 0–3, one per call; the top 10 by grade, search order breaking ties; context recall on the 79 answerable dev questions). Rule set before the run: build only if a pool nets +3 questions and human-written questions do not drop.
       - Today 79.7%; re-rank top 20 78.5% (+q117, −q85 q111); top 30 79.7% (+q04 q15 q117, −q29 q85 q111; human 69.0 → 71.4%, LLM-written 91.9 → 89.2%). The pools hold every phrase for 86.1% and 87.3%, so re-ranking could have gained up to 6.
       - Losses are list questions: graded one at a time, a chunk with a few list items does not look like an answer. Gains q04 and q15 are fact and opinion chunk misses.
       - 0 of 2,370 grades unparsed; 0.74 s per passage, so 15–22 s more per question against ~5 s per reply today.
       - **Decision: no re-ranker.** Neither pool met the rule, and it would make replies 4–5 times slower.
       - **Correction (2026-12-04):** the figures above scored the top 10 chunks only, but a list-routed question is sent its top chunk's whole note as passage [1]. Re-scored on what v5 sends (`generate.assemble_context` with each question's route; cached grades, no new model calls): today 83.5% (list-routed 84.6%, not 73.1%); re-rank top 20 79.7% (−q85 q94 q111); top 30 79.7% (+q15, −q29 q85 q94 q111). Re-ranking changes which note comes first, and the list path then sends a different note whole. The decision stands, more clearly.
       - **Dedicated reranker (2026-12-04)**, same rule, same route-aware scoring: `Qwen/Qwen3-Reranker-0.6B` (a sentence-transformers cross-encoder, `CE_INSTRUCTION` as its task, question against each chunk's `embed_text`). Today 83.5%; re-rank top 20 82.3% (+q15, −q111 q117; human 71.4 → 73.8%, LLM-written 97.3 → 91.9%, list-routed 84.6 → 76.9%); top 30 79.7% (−q10 q111 q117; human 69.0%). 3.6 s per question for 30 chunks on MPS.
       - **Decision: no dedicated reranker.** Net −1 and −3 against a +3 rule; human-written drops at a pool of 30. As with e4b, the losses are list-routed (q111, q117): a different note comes first and the list path sends that note whole.
    6. **Thinking on for `gemma4:e4b`, tried, not kept** (`pass_at_k --set think=true`, cap 4,096). Rules set before the run: stop after run 1 if more than 5 of 90 replies are empty or cut off, or the median reply is over 30 s; else make 3 runs and keep thinking only if their mean judge score is at least 62.1% (the 57.1% of the five thinking-off runs plus 5).
       - Run 1 `20261204T165524`: judge 57.8%, against 54.4–60.0% for the five thinking-off runs (`20261202T213142`, `20261203T170431` to `T173521`). Citation checks 83.3% against 64–70%. Median reply 11.8 s (max 34 s) against ~4.4 s; reply tokens (thinking included) median 523, max 2,295, so none near the cap.
       - It passed the run 1 check. To reach 62.1% over 3 runs, runs 2 and 3 would have needed 64.3% on average, above every single run of either setting, so the owner stopped there (stopping keeps the current setting, so it cannot favour a change).
       - **Decision: keep `think: false`.** Same correctness, ~2.7× slower. The better citation checks were weighed and not taken: the rule was set on correctness.
    7. **Note titles on passages (v6)** (2026-12-04). The owner's review of failing replies, where the judge was right: list replies take items from the right list and also from another note's list of the same kind; some answers are implied rather than stated (a count of 20 listed names, "first" as the first entry of a numbered list); format was followed, replies were mostly the same between runs, and nothing came from outside the notes. Passages were bare text (the title is only in `embed_text`), so the model could not tell two notes' lists apart. v6 = v5 with each passage headed `Note: <title>` and `TITLE_RULE` added to both system prompts.
       - Rule set before the runs: 3 runs (`pass_at_k --set prompt_version=v6 --k 3`); keep v6 if their mean judge score is at least 60.1% (the five v5 runs' 57.1% plus 3; it costs ~100 prompt tokens, no reply time), and `audit_replies` shows fewer list items citing only other notes than v5 (`20261202T213142`).
       - Result (runs `20261204T175529`, `20261204T181840`, `20261204T182901`, commit 08c63a3): 55.6%, 56.7%, 53.3%, mean 55.2%; pass@3 56.7%, pass^3 53.3%. By category (pass@1): fact 63.3, list 45.0, multi-note 25.9, opinion 46.7, pick 64.4, unanswerable 81.8. Audit of run 1: 32 of 168 list items cite only other notes, in 8 of 28 list-path replies (1 judged right); no v5 audit to set it against, and the score part already fails.
       - **Decision: v6 not kept.** Mean 55.2% is under the 60.1% bar and 1.9 points under v5's five runs, inside run-to-run spread. Titles did not stop items from other notes' lists. v5 stays.
    8. **List counts from code (v7)**, for answers implied by a list (the owner's intramural roster is a numbered list). `generate.find_lists` finds bullet, numbered and checkbox lists (sub-items not counted); the `list_items` tool returns every list of a passage's whole note from `notes.parquet`, items numbered and counted, so a list split across chunks is counted whole.
       - Tests on made-up notes: under the full answer prompt e4b never called the tool, wherever the rule sat, and once copied the rule's example phrase into a quote. Under a short prompt of its own it called it for "how many" and "last" and for nothing else. So v7 makes two calls: a selection call (`TOOL_SELECT`, temperature 0, tool offered; <1 s warm), the tool run in code, then the answer with `LIST COUNTS` after the passages (`TOOL_RULE`). On a 23-name roster of which only the first 12 were sent, v6-style answering said 12; v7 said 23. "First" questions rarely call the tool; item 1 is in the passage anyway.
       - Built on v6, then moved onto v5 before any run once v6 was not kept (no titles, `TOOL_RULE` after "Do not use outside knowledge."). Rule, set before the runs: 3 runs, mean judge score at least 3 points above the stage-5 winner's, and unanswerable questions not lower. `tool_calls` per question (per-question file) and `tool_share` per run (results) show where it fired.
       - Result (runs `20261204T191132`, `20261204T192659`, `20261204T194231`, commit d7a5f3d): 55.6%, 56.7%, 57.8%, mean 56.7%; pass@3 58.9%, pass^3 55.6%; unanswerable 81.8%. The tool fired on 15 of 90 questions (14-15 per run). Pass@1 against v5's five runs: list 45.0 → 51.7, multi-note 28.9 → 3.7, other categories within 1-2 points. Of the questions that moved by half a pass or more, the tool fired on q120, q85, q132 (gained) and q29, q117 (lost), about +0.6 questions net. Multi-note's drop is mostly on questions where the tool never fired (q13, q32, q35), and n is 9 with half-passing questions: read it as noise or the longer prompt, not the tool.
       - **Decision: v7 not kept.** 56.7% is under the 60.1% bar and level with v5. The count helps a few list questions but loses about as many. v5 stays the stage-5 winner.
    9. **Top note whole for every route** (2026-12-05, after the holdout, tuned on all 134 questions; scores not reported as unseen). Of the 14 holdout questions without every phrase sent, 7 had the gold note ranked first or second but not the chunk with the answer (long notes); `neighbour_check`'s ±1 window inside today's budget cannot reach those. `note_check.py` (search only) scores context recall of today against the list path's passages for every question (top note window 2000 or 4000 tokens, or the top two notes), with tokens sent.
       - Rule set before the run: build v8 (v5 with the top note whole for every route) only if a method nets +3 questions over today, human-written questions do not drop, and its median tokens for questions not routed to list stay under 2× today's.
       - Result (117 answerable questions with phrases, routes from the v5 dev and holdout runs): today 78.6%; note 2000 81.2% (+q15 q54 q56, none lost; human 66.1 → 71.0%; median tokens not list 1004 → 1475, 1.47×); note 4000 82.1% (+q53 as well; 1.63×; 90th percentile 3556 against 2388); 2 notes 2000 84.6% (+7, multi-note 53.8 → 69.2%) but 2.24× the tokens, so it fails the rule. Pick 73.9 → 82.6% at 2000. Six questions cannot pass any method (phrase not in the gold notes: q01 q03 q22 q34 q41 q49).
       - **Decision: build v8 with the 2000-token window** (the list path's own `list_note_tokens`, one setting for both). 4000 adds one question for 50% more tokens at the 90th percentile.
       - Answer rule, set before the runs: 3 runs on dev and 3 on holdout (`pass_at_k --set prompt_version=v8 --k 3`, then with `--split holdout --confirm-holdout`). Keep v8 if its pass@1 over all 134 questions is not below v5's (dev 57.1% × 90 and holdout 48.2% × 44: 54.2%), and median `answer_s` rises by less than 25% (v5: 4.4 s over its 10 runs, so under 5.5 s).
       - Result (commit b278434; dev `20261205T002738`, `T003829`, `T004912`: 57.8, 55.6, 55.6%; holdout `20261205T010636`, `T011215`, `T011746`: 45.5, 47.7, 45.5%): pass@1 over 134 is 53.0% against v5's 54.2% (paired bootstrap −1.2, 95% CI −6.1 to 3.8); median `answer_s` 4.82 s (v5 4.41).
       - The three questions whose answer it brings into context pass: q54 and q56 every run, q15 2 of 3 (all 0 under v5). By router label, net questions against v5: fact +3.9, opinion −3.3, list −2.2, others 0. List-routed questions get the same prompt under both, so their −2.2 is run-to-run noise, and the opinion drop is the same size.
       - **Decision: v8 not kept** by the rule (pass@1 below v5's). The gain it was built for is real but about 3 questions, under the noise of 3 runs; v5 stays.
    10. **Top note whole for fact-routed questions only (v9)** (2026-12-05, owner's call). Chosen from v8's runs on the same questions: fact-routed questions netted +3.9, and q15 q54 q56 are all fact-routed; opinion-routed ones (−3.3) keep v5's chunks. Picked from the data it is tested on, so it flatters itself; the list-routed −2.2 under identical prompts shows the size of the noise.
       - Rule, set before the runs, as v8's: 3 dev and 3 holdout runs; keep v9 if pass@1 over all 134 questions is not below v5's 54.2% and median `answer_s` stays under 5.5 s.
       - Result (commit 5ed81eb, which only added tests after 4027b1e; dev `20261205T144217`, `T145327`, `T150408`: 57.8, 56.7, 64.4%; holdout `20261205T151526`, `T152118`, `T152707`: 50.0% each): pass@1 over 134 is 56.5% (dev 59.6%, holdout 50.0%) against v5's 54.2% (paired bootstrap +2.3, 95% CI −1.4 to 6.3); median `answer_s` 4.81 s. By router label, net questions against v5: fact +3.9 (as v8), opinion +0.4 (v8's −3.3 was noise), list −1.2 (identical prompts). q54 and q56 pass every run, q15 1 of 3.
       - **Decision: lock v9** (`config.yaml`). It meets the not-worse rule; the gain itself is inside the noise and was picked on these questions. The 48.2% holdout figure stays the reported one.
    11. **Answer length set by the question (v10)** (2026-12-07, from the owner's ratings on the web page, not the question set). Journal questions such as "what happened on <event>?" got one true detail when the 10 passages read held several (seen on one rated answer: the other details were among the passages). v10 = v9 with rule 1 "one sentence under 25 words for one fact; for what happened / how it went, each thing the passages say, in order, at most 5 sentences", and one quote per passage (all `check_citations` asks). Rule 2 is v2's guard against padding. No new route: the prompt changes, the routing does not.
       - Two checks, because the question set was written over the notes folder and holds few what-happened questions: (a) the not-worse rule on the question set, as v9's (3 dev runs, `compare_runs` against v9; watch the citation-check rate and phrase-y / judge-not-y replies, the v2 padding signs); (b) `replay.py --prompt-version v10` over the owner's rated web answers, better / same / worse by hand, good-rated ones included to catch padding.
       - Result (one dev run, `20261207T000718`, code as committed in 955f55b although the row says 6308eea+dirty; judged by gemma4:12b; `compare_runs` against v9's `20261205T144217`): judge 56.7% vs 57.8%, −1.1 points (95% CI −10.0 to +7.8), a tie inside v9's own run-to-run range (56.7–64.4%). Pick questions 12 → 9 (q102 q50 q52 q62 lost, q51 gained); replies with every key phrase but judged not right 9 → 12 (new: q102 q40 q62), the v2 padding sign. Citation checks 65.6% → 17.8%.
       - Why the citations failed (`cite_counts.py`, counts per router label): replies that cite but never quote 18 → 54 of 90 (fact-routed 2 → 21, opinion-routed 1 → 12); no citation at all 1 → 9; grouped-only citations 4 → 6. Rule 4's "later claims need only the number" was read as "quotes optional". The list path (prompt unchanged) moved within noise (no-quote 15 → 17). Seen in passing: v9's list replies already lack quotes in 15 of 28, most of v9's citation failures.
       - **Decision: v10 not adopted** (2026-12-07). Not run on replay; the remaining two dev runs were not made.
    12. **v11 = v10 with v9's quote rule back** (2026-12-07): "With each citation, include a short exact quote", word for word as v1–v9. Same two checks and rule as item 11 (3 dev runs against v9; replay over the rated web answers).
       - **Correction (2026-12-07):** this entry and commit 52fa32e said the length rule was v11's only change from v9. Wrong: v10, and so v11, also added rule 2 ("Include only what the passages state. Never add a detail that is not in them, even if it seems likely", from v2), which v9 does not have. v11 differs from v9 in rules 1 and 2.
       - Result (one dev run, `20261207T002553`, judged by gemma4:12b, against v9's `20261205T144217`): judge 56.7% vs 57.8%, −1.1 points (95% CI −8.9 to +5.6), a tie. Citation checks 54.4% (v9 65.6%, v10 17.8%): cites-without-quote back to 22 (v9 18); the rest of the drop is opinion-routed (18 → 13 ok) and multi-note-routed (5 → 2), most of them quoting every cited passage, so likely quotes not exact; one bad quote fails a reply, so longer replies fail more often. Every key phrase but judged not right: 9 → 14.
       - Across v9's three dev runs, v10 and v11: q50 q52 q62 q42 were y in all three v9 runs and n in both v10 and v11 (q102 y p y, then n n); q125 y y y, y, then n. Gained in both: q51 (n n n → y y, replies 17 → 87–101 tokens) and q105 (p p p → y y), the richer answers wanted. q120 q122 (list path, prompt unchanged) are noise: y in a v9 run too. Rule 1 or rule 2 (both shared by v10 and v11) costs about five pick- and fact-type questions for two gains.
       - Owner's review of v11's losses: q50 wrong answer, length fine; q52 NOT FOUND although the answer was the top of the list; q62 NOT FOUND while citing the passage that holds the answer (owner would pass it); q42 NOT FOUND while citing the right note; q125 confused, length fine. Three of five are NOT FOUND over the right passage, which points at rule 2 (over-caution) more than at the length rule.
       - **Decision: v11 not adopted** (2026-12-07).
    13. **v12 = v9 with only rule 1 changed** (2026-12-07): `SYSTEM_V1` with rule 1 replaced by v10's length rule; no rule 2. Separates the two: if v12 keeps q51 / q105 and recovers q50 q52 q62 q42, rule 2 caused the NOT FOUNDs. Same checks as item 11; `cite_counts` now also counts NOT FOUND replies that cite a passage (`nf_cited`).
       - Result (one dev run, `20261207T144850`, judged by gemma4:12b, against v9's `20261205T144217`): judge 56.7% vs 57.8%, −1.1 points (95% CI −7.8 to +6.7), a tie. Citation checks 45.6% (v11 54.4%, v9 65.6%), the drop on fact-routed replies (25 → 17 ok: no quote 2 → 7, no citation 1 → 5, grouped only 3 → 4); opinion-routed 13 of 20 ok, as v11.
       - By router label, judge y: fact-routed 27 → 24 (q102 q125 q50 lost, as in v10 and v11), opinion-routed 12 → 15 (q105 q40 q51 q82 gained, q42 lost), list / multi-note / pick 13 → 12. Of the NOT FOUND losses only q62 came back without rule 2 (q52, q42 still lost), so the length rule, not rule 2, costs the fact-routed questions; on opinion-routed ones it helps.
       - The owner's "NOT FOUND while citing" replies (v11's q62, q42) decline in other words ("the passages don't say"), so `nf_cited` (NOT FOUND only) read 0 for them; it now also matches such wording, and `declined` counts every declining reply.
       - **Decision: v12 not adopted** (2026-12-07); its prompt is kept for opinion-routed questions in v13.
    14. **v13 = v9, with v12's prompt for opinion-routed questions only** (2026-12-07, owner's call): `route_systems` maps a router label to its own system prompt (`generate.system_for`). Opinion → `SYSTEM_V12`; list keeps `SYSTEM_LIST`, which already has no word limit; fact, pick, multi-note and unrouted keep `SYSTEM_V1`. Passages are v9's for every label. The router is reliable for opinion (93%, `route_check`).
       - Expectation from v12's run, on the same questions so it flatters v13 as v9's choice flattered v9: fact-routed back to v9's, opinion-routed near v12's 15, about +3 of 90. The not-worse rule and 3 dev runs, as item 10.
       - The owner's journal questions help only if the router calls them opinion. The chat and web page now record the answer prompt's router label in each reply's trace (`label`) and step line ("answer: opinion question, …"), the feedback export carries it, and `feedback.py` counts ratings by it; `replay.py` prints it beside each answer.
       - **Scoring change (2026-12-07):** `check_citations` now reads grouped citations (`[2, 5]`) as citing each number; it read only `[n]`, so a reply citing only groups failed as "no citations" (3 of v13's 9 opinion-routed failures in `20261207T152013` were grouped only). `citations_ok` of earlier runs used the old reading; `audit_replies --run <id>` prints a run's rate under both. Compare v13 and v9 citation rates under the same check.
       - Result, 3 dev runs (judged by gemma4:12b; v9's three, `20261205T144217` `T145327` `T150408`, as base): judge 62.2 / 63.3 / 61.1% (`20261207T152013` on 8fa482a, `T154256` on 8fa482a, `T160039` on a9114c4), mean 62.2% vs v9's 57.8 / 56.7 / 64.4%, mean 59.6%: +2.6 points, steadier (a 2-point spread vs 8). First run against `T144217`: fact-routed 27 → 27, opinion-routed 12 → 15 (q105 q40 q51 q82 gained, q42 lost), every key phrase but judged not right 9 → 8. Not worse, as the rule asked; inside the ~5-point tie of the general reading below, so the replay decided it.
       - Citation checks under the current check (`audit_replies`): v9 60 / 60 / 61 of 90 (59 each as saved; q57, q87 cite only groups), v13 52 / 54 / 56. About 6 of 90 fewer, from longer opinion-routed replies (one bad quote fails a reply). **Correction:** the reply that brought this up expected the grouped-citation fix to close part of the gap; it did not (v13's grouped citations carry no quote and still fail).
       - Speed: median `answer_s` 6.5 / 5.8 / 5.2 s vs v9's 4.5–4.8. v9 was locked under "median under 5.5 s"; the median over v13's runs, 5.8, breaks it. Read as laptop load (falling run by run with reply length unchanged, the last on an idle laptop under 5.5); the owner accepted it.
       - Owner's replay (`replay.py --prompt-version v13`, 16 rated web answers, better / same / worse by hand; rule suggested before the replay: better clearly above worse on partial / wrong ones, at most about one good one worse): 5 / 10 / 1 overall; partial or wrong 3 / 7 / 1, good 2 / 3 / 0. By the answer's router label: opinion 3 / 1 / 0; multi-note 0 / 4 / 1, fact 1 / 2 / 0, list 1 / 1 / 0, no answer model 0 / 2 / 0. The non-opinion ones had the same prompt as before, so their 2 better / 1 worse is the replay's own noise (index refreshed, temperature 0.1).
       - **Decision: v13 adopted** (2026-12-07, owner; `config.yaml`).
    15. **v14 = v13 with multi-note-routed questions on the length rule too** (2026-12-07): in the replay, 4 of the 9 partial answers were multi-note-routed and unchanged under v13, which gave them v9's prompt; the owner's "what happened on <event>" questions may route there. On the question set only 6 questions are multi-note-routed; under v11 and v12 (length rule for all) they kept 3 of 6 judge y and fell 5 → 2 on citation checks, so the measurable risk is citations. Checks: 3 dev runs against v13's, not worse; the replay over the multi-note-routed answers is the main test.
       - Result, 3 dev runs (`variant_check --new v14`, on 0b6ee95, judged by gemma4:12b; v13's three as base): judge 64.4 / 64.4 / 62.2% (`20261207T173952`, `T175109`, `T180140`), mean 63.7% vs v13's 62.2%: +1.5 points (95% CI −1.5 to +4.4), a tie, not worse. The change's own group did not move: multi-note-routed 3.0 → 3.0 y per run of 6; the rest is noise on unchanged prompts (list-routed 9.7 → 12.0, fact-routed 27.3 → 26.3). No question right in every run of one version and none of the other.
       - Costs: citation checks 57.8 / 54.4 / 56.7% (v13 57.8 / 60.0 / 62.2%), about 3 of 90 fewer, as expected from longer multi-note-routed replies (not confirmed with `cite_counts`); every key phrase but judged not right 9 / 8 / 10 per run (v13 8 / 7 / 8).
       - Speed: median `answer_s` 5.0 / 4.6 / 4.6 s, under the 5.5 s limit. With longer replies than v13, this supports reading v13's 6.5 / 5.8 s runs as laptop load.
       - Owner's replay (`replay.py --prompt-version v14`, the same 16 rated web answers; better / same / worse by the answer's router label): multi-note 5 / 0 / 0 (v13: 0 / 4 / 1), all four partial ones better and one good one; opinion 3 / 1 / 0, fact 1 / 2 / 0, list 1 / 1 / 0, no answer model 0 / 2 / 0, each exactly as under v13, so the replay repeats itself on unchanged prompts and the fact / list "better" ones are a lasting change against the originally rated answers (index or escape fix), not the prompt. Overall 10 / 6 / 0. Caveats: five questions, and the replay is not blind (the owner knows which answer is new).
       - **Decision: v14 adopted** (2026-12-07, owner; `config.yaml`).
    16. **v14 on the spent holdout** (2026-12-07). The holdout is spent (owner, 2026-12-05), so this is no unseen-question score; it checks the v10–v14 changes, made on dev and the owner's replay, on 44 questions none of them were shaped by. Base: v9's holdout runs `20261205T151526`, `T152118`, `T152707` (50.0% each).
       - Rule, set before the runs (owner, 2026-12-07): 3 holdout runs of v14 (`pass_at_k --split holdout --confirm-holdout --k 3`); keep v14 if its mean judge score is no more than one question (2.3 points) below v9's, i.e. at least ~47.7%. If it falls further, look at which router labels lost before deciding whether to go back to v9.
       - Result (commit fe702b8; holdout `20261207T191630`, `T192217`, `T192758`: 52.3, 50.0, 52.3%; judged by gemma4:12b): mean 51.5% against v9's 50.0%, +1.5 points (paired bootstrap 95% CI +0.0 to +3.8), so the rule holds (at least ~47.7%). No question right in every run of one version and none of the other: the two answer the holdout almost alike.
       - By router label, judge y per run: fact 10.0 = 10.0 (18), list 5.0 → 5.3 (12), multi-note 1.0 = 1.0 (2), opinion 6.0 → 6.3 (11), pick 0 = 0 (1). Only 13 of 44 holdout questions are opinion- or multi-note-routed, the ones v14 changes, so the holdout shows no harm and says little about the gain; the owner's replay remains the evidence for that.
       - Citation checks 63.6 / 68.2 / 68.2% (v9 65.9 / 68.2 / 65.9%, as saved under the old reading of grouped citations): level, unlike dev's ~3-of-90 cost. Median `answer_s` 4.9 s for both. Every key phrase but judged not right 6 / 7 / 7 per run (v9 7 / 7 / 7).
       - **Decision: keep v14** (2026-12-07, by the rule set before the runs). Not an unseen-question score: the holdout is spent, and 48.2% stays the reported figure.
 Not worse is enough: the context gain is measured, the answer gain (~3 questions) is below run-to-run noise.
  - **Reading:** a variant is kept only if it beats the current best outside the tie (~5 points); on a tie keep the simpler prompt. Look at per-category judge_acc too: a variant aimed at lists may move list questions alone. For a variant that wins or ties for the lead, hand-check the questions where its verdicts differ from the current best's, as in stage 4 (the judge is still the answer model's family).
  - Prompt variants are written after reading dev failures, so dev scores flatter them; the holdout (stage 7) is the check.
- **Which questions fail, across the 13 judged runs** (12 stage-4 runs and v2, question file `bfb1c426b2a5`, from `eval/per_question`):
  - Mostly the same ones. 19 are never judged y and 18 always. 37 are y in 3 runs or fewer, 31 in 10 or more, and only 22 in between. About 60% of the variance in y is between questions, not between runs.
  - Your own questions are harder: 26 of the 50 human-written are y in 3 runs or fewer, against 11 of the 40 LLM-written. Multi-note never works: none of the 9 is y in 10 or more runs. 10 of the 20 list questions are y in 3 or fewer.
  - **Where the answer is lost** (answerable questions, y in ≤3 runs / in more):

    | first stage that loses it | ≤3 of 13 | more |
    |---|---|---|
    | retrieval: no gold note in the top 5 | 3 | 0 |
    | chunk: the note is found, not all key phrases are in the 10 chunks sent | 10 | 5 |
    | generation: every key phrase was sent | 23 | 38 |

    Doubling to 20 chunks gives 3 of the 10 consistent chunk misses all their phrases. q01 and q49 have phrases that are not in their gold notes at all: question fixes, to batch (§7 rules). The generation 23 include the judge's strictness on lists, which the v2 hand check sizes.
  - Sorting by the stage that loses the answer says what to change; the question categories say what kind of question it is. Both are needed: the stage from the per-question files, the type for routing (below).
- **Proposed stage 5b, routing by question type** (after the v2 hand check):
  - **Idea:** a local model labels each question from its text alone (fact, pick, list, multi-note, opinion), and each type gets its own path. List: the whole top note and a list prompt. Pick: passages with their dates, in date order, and a pick prompt. Multi-note: sub-questions, retrieved separately and merged. Fact and opinion: today's path.
  - **Why:** the consistent failures cluster by type, and v2 showed one prompt for every type trading fact and pick losses for opinion gains. A list path that sends the whole note also covers the list chunk misses (q18 q23 q30 q94 q111 among the consistent ones). Fact and opinion chunk misses (q04 q15 q45) are not covered by routing; sending neighbouring chunks is a separate fix.
  - **Gate: `route_check.py`**, run before building any path. It labels the dev questions with the answer model (`gemma4:e4b`; `--model` for another; `--repeat 2` counts flips) and scores the labels against your categories: accuracy, per category, a confusion table, misrouted ids. Ids and labels only go to `eval/routing/`. §5.7 defines list and multi-note by where the answer sits in the notes, and the router sees only the question, so those two are where it should miss. Read the columns too: a question misrouted to fact or opinion gets today's path (no loss), but a fact question routed to list gets a whole note, which can hurt.
  - **Then** each path is its own experiment, judged on its own category against v1. Categories have 9–20 questions, so per-category ties are wide; hand-check the differing replies, as in stage 4. Paths that change retrieval (whole note, sub-questions) leave stages 1–3's locks standing only for the fact and opinion path.
  - Router prompt and paths are built on dev; `route_check --split holdout --confirm-holdout` and the stage-7 holdout run check them once.
  - **`route_check` result** (gemma4:e4b, router prompt `baf99f1fabc8`, 2 passes, `eval/routing/20261201T171406_gemma4_e4b.csv`): 62% of 79 answerable routed to their own category; 0 flips; 0.5 s per question.

    | category | n | right | misses went to |
    |---|---|---|---|
    | list | 20 | 90% | multi-note 2 (q23 q114) |
    | opinion | 15 | 93% | multi-note 1 |
    | fact | 20 | 80% | list 2 (q14 q85), multi-note 2 |
    | pick | 15 | 7% | fact 8, opinion 5, multi-note 1 |
    | multi-note | 9 | 0% | list 6, fact 2, opinion 1 |

    Unanswerable went to fact 9, list 2. Pick and multi-note are defined by the notes (several entries to choose from; several notes to combine), so the question alone cannot show them: a pick question reads as a fact question. Tuning the router prompt on these labels would fit dev, not fix that.
  - **Revised 5b:**
    - **List path** (router says list): the whole top note, or the part of it around the best chunk if it is long, as passage [1], then the usual ranked chunks not already in it, and a list prompt. Expanding instead of replacing keeps misroutes cheap: the 6 multi-note and 2 fact questions routed to list get more context and lose none. It catches 4 of the 5 consistent list chunk misses (q18 q30 q94 q111; not q23). Built as `prompt_version` v3, judged on list questions against v1, with a hand check of the differing replies.
      - **How v3 works** (`generate.build_context`, router in `router.py`): the answer model labels the question first (~0.5 s). Not list: v1 exactly. List: the top chunk's note as passage [1], whole if it fits in 2,000 embedder tokens, else the run of its chunks around the top chunk (overlap paragraphs kept once), then every other top-`k_final` chunk not inside it, and `SYSTEM_LIST`: items from the note that holds the list, others only if a passage clearly continues it, one per line, each cited.
      - The router's label is saved per question (`route` in the answers file and in `eval/per_question`), so results split by route without a re-run. Context recall columns still describe the ranked chunks, not passage [1].
      - Run: `evaluate --answers --set prompt_version=v3`, then `judge --run <id>`, then `compare_runs --base 20261127T174048 --new <id>`: the judge difference with its interval, y gained and lost per category and per router label, the non-list questions routed to list, and replies with every key phrase that the judge did not pass (the v2 padding signal; hand-check those first).
      - **Result** (run `20261201T185130` against v1 `20261127T174048`, `compare_runs`): judge 54.4% against 50.0%, a tie overall (+4.4, CI −3.3 to +12.2). The 62 questions not routed to list got the same verdict in both runs, so every change came from the 28 routed to list: 8 gained (q111 q132 q24 q29 q94 list; q127 multi-note; q14 q85 fact, misrouted to list), 4 lost (q78 q89 list, q117 multi-note, q65 unanswerable routed to list). Citation checks 73.3% → 60.0%; replies with every key phrase that the judge did not pass 3 → 7.
      - **Hand check** (15 replies: the 12 that changed on the list path and the new phrase-but-not-judged ones; 9 more carried from v1; `judge-check` on 22 settled): judge 86%, 0 false passes, 3 false fails (q21 q101 q106); phrase score 68%, 3 false passes (q35 q78 q89).
        - Gains confirmed by hand: 7 of 8 (q85 unsettled). q111, q94 and q14 were never y in the 13 earlier runs.
        - Losses: q89, q78, q65 real. q117 is not: the owner failed v1's reply in the stage-4 review (a judge false pass there), so both runs are wrong.
        - q21 and q101: the owner passed v3's replies, which the judge failed; v1's were judged not right (not hand-checked), so probably 2 more gains.
        - By hand, 7 to 9 gains against 3 losses on the list path, about +4 to +6 of 90 overall; 7 to 3 alone is not significant (sign test p ≈ 0.34), but the gains are where the path aimed, including questions nothing else answered.
        - Owner's notes on the losses: q78 took items from the right note and also from wrong ones (SYSTEM_LIST rule 2 did not hold). q89 got the inference wrong; arguably right, marked p. q65 (unanswerable) went to the note where the answer would be and then answered from it instead of declining.

      **Decision: lock v3** (`prompt_version: v3`). Gains held up by hand and nothing changed off the list path; the cost is a ~0.5 s router call and lower citation checks on list replies. Open, for a later variant against v3: items from wrong notes (q78) and answering an unanswerable question from the whole note (q65).
    - **Fact, opinion, and everything not routed to list:** today's path (v1).
    - **Pick:** needs dates on passages for every question (the latest value wins), not routing. Notes have no dates in their titles and ingest keeps none (dates are out of scope, §1); dates inside the markdown text would have to be found first. Owner (2026-12-01): some pick questions' notes have dates, some do not, and new entries go at the top or the bottom, so neither dates nor position within a note marks the latest reliably. Pick stays a known limit for now.
    - **Multi-note:** parked. No signal in the question; a later option is the shape of the retrieved hits (top chunks spread over several notes).
- **Audit of v3** (`audit_replies --run 20261201T185130`: rebuilt passages, no model; `eval/audit/20261201T185130.csv`):
  - Citation check failed on 36 of 90 (list path 20 of 28): citation without a quote 20 (17 on the list path), quote not in the cited passage 7, no citations 8 (6 of them judged y), a non-existent passage 1. The list-path drop is mostly "no quote": `generate.CITE` ignores quotes under 8 characters, so a one-word item quoted as itself ("tent") counts as unquoted. A checker artefact more than fabrication.
  - List path: 53 of 218 items cite only other notes, and 50 match no line of passage [1]. Replies with every item from passage [1] (13) were judged y on 11; replies with items from other notes (11) on 2 (q14, q127: a fact and a multi-note question, which can need other notes; q101 also right by hand). q78 took 15 of its 32 items from other notes, matching the owner's note. So dropping other-note items in code would likely help real lists but hurt the misrouted questions that gained.
  - Markdown bullets: passage [1] has bullets in 26 of 28, but replies mention 72 of 586; notes hold several lists, so the share says little.
- **Stage 5c, rare-word boost** (retrieval; `rare_boost`, `rare_max_df`, logged keys): names and places embed poorly, and stage 2's BM25 blend hurt human questions, so only question words that occur in at most `rare_max_df` of the chunks count, and only chunks containing them get `rare_boost` × (share of those words they contain) added to the dense score. A question with no rare word searches exactly as before. `n_rare` per question in `eval/per_question` (a count, never the words) splits results by the questions the boost touches.
  - Run (retrieval only, seconds each): `sweep rare_boost=0,0.02,0.05,0.1 rare_max_df=0.005,0.01,0.02` (10 runs after pruning). Read `compare --metric context` and `--source human`, and context recall on the `n_rare > 0` questions against the boost-off run. Kept only if it raises context recall without lowering it on questions it touches; then an answer run against v3.
  - **Sweep** (commit `88714e1`, `20261202T163114` boost off to `T163225`; 150:10, 79 questions with phrases). Context recall: off 77.2; 0.02 77.2 at every `rare_max_df` (ranks only); 0.05 79.8 at every `rare_max_df`; 0.1 75.9–78.5. All tie (CI includes 0). Human questions: off, 0.02 and 0.05 all 69.0; 0.1 64.3–66.7.
    - "Rare" is not rare: at 0.01, 75 of 79 questions have at least one rare word. The bonus is small enough at 0.05 to break near-ties only.
    - 0.05 / 0.01 (chosen): gains q82 and q111 (gold note into context), loses none. Gold rank better on 8, worse on 3 (q01 1st → 2nd, q04 and q13 3rd → 4th, all human). 0.05 / 0.005 also gains q117 but loses q79; 0.1 loses q10, q29, q79, q127 or q37 depending on `rare_max_df`.
  - **Answer run** `20261202T163434` (e4b, v3, boost 0.05 / 0.01) against `20261201T185130`: judge 55.6% against 54.4%, +1.1 (CI −3.3 to +5.6), tie. Gained q82, q106, q52; lost q125, q64. Only q82 traces to the boost (gold rank 20th → 3rd); the others had the same gold rank in both runs, so likely run-to-run noise (temperature 0.1, no seed) or other passages reordering. q111 and q01 stayed right; every route the same. Not hand-checked.
  - **Decision: lock `rare_boost: 0.05`, `rare_max_df: 0.01`.** It met the test set before the run (context recall up on questions it touches, down on none, human questions unchanged), and the answer run shows no harm. Unlike earlier ties, which kept the baseline, this one passed a pre-set retrieval test. Cost: two settings, a token scan per question.
- **LFM3-1.7B trial** (2026-12-02; `lfm3:1.7b`, nvfp4 build, as a smaller answer model: 1.7 GB model against 9.5 GB for `gemma4:e4b`, memory in use not measured; dev, question file `bfb1c426b2a5`, judge `gemma4:12b`). **Decision: keep `gemma4:e4b`.**
  - **Thinking off** (v3; `20261202T114313` 150:10 54.4%, `T115745` 150:20 50.0%, `T121758` 250:6 52.2%, `T123447` 250:12 46.7%): **not valid scores.** The model reasons inside the reply, so the judge graded drafts (replies ~360–430 tokens, citation checks 6–9%). Liquid's docs advise against thinking off.
  - **Thinking on** (`think: true`, logged key, added for this; cap 4,096 tokens; 150:10): v3 `20261202T133419` judge 44.4%, v1 `T142303` 40.0%, against e4b's 54.4% (`20261201T185130`) and 50.0% (`20261127T174048`). 32 and 29 of 90 replies were empty (thinking used the whole cap); about 30 s per reply (e4b v3: 5.2 s); citation checks 37% and 41%.
  - The judge first passed 24 of the 32 empty v3 replies (it showed 71.1%, and 63.3% for v1). An empty reply is now n by rule in `judge.py`, and both runs were re-judged. Earlier runs have no empty replies.
  - **Hand check** (v3 against e4b v3: the 11 questions LFM finished where the verdicts differed): the judge had 1 false fail (q128) and no false pass on LFM. With the owner's verdicts, LFM alone right on 6, e4b alone on 3, both on 2: too few to separate them. With the reviewed corrections on both runs, LFM has 41 of 90 and e4b 52. On the 58 questions LFM finished, 41 against 38, which favours LFM because its unfinished questions are left out.
  - **Not tried:** a higher thinking cap (owner stopped: replies would be slower still); thinking off with a forced JSON format (tested on made-up passages only: under 1 s, but weak citations and some stuck replies; owner does not want thinking off).

**pass@k and pass^k** (`pass_at_k.py`). Answers run at temperature 0.1 with no seed, so one run is one sample. The script makes judged answer runs of one configuration until there are k (5, fixed before the holdout), reusing any that exist, and reports pass@j (at least one of j runs passes a question) and pass^j (all j do) for j = 1..k, per category, with the unstable questions. pass@1 is the mean judge accuracy. Run it on dev first: it rehearses the holdout command, gives the dev figure to compare the holdout with, and sizes run-to-run noise for later experiments. The v5 run `20261202T213142` counts as a dev repeat, but v5 was locked because that run scored high, so a dev figure that includes it may read slightly high.

**Holdout result (stage 7, 2026-12-04).** Locked config (v5, gemma4:e4b, 150-token chunks, `k_final` 10, rare boost 0.05 / 0.01, think off), commit 991552c, runs `20261204T200813`, `T201352`, `T201913`, `T202450`, `T203036`, 44 questions, judge gemma4:12b.
  - Runs 50.0, 47.7, 45.5, 47.7, 50.0%: pass@1 48.2% (95% CI 34.5 to 61.8, bootstrap over questions), pass@5 52.3%, pass^5 40.9%. Dev, same config, five runs: 57.1 / 63.3 / 51.1%.
  - The holdout has no unanswerable questions (dev has 11, passing 81.8%). On answerable questions only, dev pass@1 is about 53.7%, so the like-for-like gap is ~5.5 points, inside the holdout's interval.
  - Retrieval, not generation, accounts for the gap: recall@5 93.4% (dev 96.8%), but context recall 63.2% (dev 79.7%). 14 of 44 holdout questions do not get every key phrase sent, 12 of them with the right note in the top 5; they pass 14.3%, the other 30 pass 64.0%. By category (pass@1, ctx): fact 33.3 / 55.6%, pick 32.5 / 37.5% (dev 66.7 / 93.3%), list 52.0 / 80.0%, opinion 65.7 / 85.7%, multi-note 25.0 / 50.0%.
  - Human-written questions pass 41.7% (24), LLM-written 56.0% (20); on dev 56.4% and 58.0%.
  - Baseline (v1, `rare_boost` 0, everything else locked; runs `20261205T000025`, `T000519`, `T000928`, `T001321`, `T001711`; the last four logged `b661acb+dirty` from an uncommitted context.md edit, no code change): 34.1–36.4%, pass@1 35.5%, pass@5 40.9%, pass^5 31.8%. Locked config minus baseline: +12.7 points (paired bootstrap 95% CI 0.0 to 25.5; 2.6% of resamples ≤ 0). Context recall is the same 63.2% for both: the gain is generation (v3–v5), not retrieval. Human-written 14.2 → 41.7%, LLM-written 61.0 → 56.0%; list 34.0 → 52.0%, opinion 45.7 → 65.7%, pick 25.0 → 32.5% (though pick context recall 50.0 → 37.5% with the rare boost), fact and multi-note level.
  - Not run: `route_check --split holdout`.

**Gold-context ceiling (2026-12-05, after the holdout; v9, commit 289797e).** The gold notes replace retrieval (§5.7), 3 runs each: dev `20261205T230709`, `T231459`, `T232251`; holdout `20261205T233500`, `T233929`, `T234334`. Against v9's own runs on the same answerable questions (dev `20261205T144217`–`T150408`, holdout `T151526`–`T152707`), pass@1:
  - All 117 answerable: gold 57.5% against v9 53.6% (+4.0, paired bootstrap 95% CI −4.3 to +12.0). Dev 58.6 against 56.5% (79); holdout 55.3 against 47.4% (38, +7.9, CI −7.9 to +23.7). Gold better on 19 questions, worse on 11.
  - So the pipeline reaches ~93% of what the model scores when handed the right notes: what is left is mostly generation, as the failure analysis found (64% of consistent failures). Retrieval accounts for most of the dev-to-holdout drop: v9 falls 9.1 points from dev to holdout, gold 3.3.
  - Where retrieval missed a key phrase (`ctx_all` 0): gold 29.2 → 41.7% (dev, 16), 21.4 → 47.6% (holdout, 14). Where every phrase was sent: level (63.0 against 63.5%; 59.7 against 62.5%).
  - Notes cut to a window (`gold_cut_share` 33% dev, 50% holdout): gold no better (38.5 against 44.9%; 42.1 both), so for long notes the window misses the answer too and this ceiling reads low. Notes sent whole: 68.6 against 62.3% (dev), 68.4 against 52.6% (holdout).
  - Opinion is lower with gold (53.3 against 60.0%, 57.1 against 71.4%; n 15 and 7): noise, or the ranked chunks hold more of the owner's other thoughts than one note.
  - Gold prompts are shorter (mean 1,177 and 1,342 tokens) and replies faster (median 3.3–4.7 s).
  - Lesson: a gold-context run beside the first answer-model comparison (stage 4, once the judge was validated) would have split retrieval from generation failures in one run, instead of the 13-run failure analysis in stage 5, and flagged long notes before v8 and v9. It would not have changed the model choice: stage 4 already gave every model the same retrieved passages, and the pipeline score is the one that matters.
  - **Correction:** the holdout has 6 unanswerable questions (q63 q66 q71 q72 q96 q100; v9 passed 4 of 6 in each run), not none as stated above. The ~5.5-point "like-for-like" gap in that bullet is therefore off; answerable-only v9 is 56.5% dev against 47.4% holdout.
  - **Decision (owner, 2026-12-05): the holdout is spent.** 48.2% is the last reported figure. Later changes may be tuned on all 134 questions, holdout included, to make the tool better; their scores are never reported as unseen-question performance.

**Thinking text.** From 2026-12-03 an answer run saves each reply's thinking in a `thinking` column of `<data>/answers/<run_id>.csv` (blank when `think` is off). It is for reading only: the judge, citation check and review sheet see the reply alone.

`key_phrases` stay as the deterministic score and drive context recall. Every answerable question needs an `expected_answer` for the judge.

**Rules.**
- Change one stage at a time.
- Run `check_embeddings.py` once on each new chunk size or model.
- Do not edit questions after seeing scores (an edit also changes the question hash, which resets `compare`).
- Do not look at the holdout until the end.

## 8. Execution steps

| # | Step | Status |
|---|---|---|
| 0 | Setup: uv project, Ollama + `qwen3.5:4b`, sentence-transformers, offline check | done |
| 1 | Ingest + stats | done |
| 2 | Chunk + stats | done |
| 3 | Embed + embedding checks | done |
| 4 | Search: dense, BM25, hybrid, `kind` filter | done |
| 5 | Generate with citation check (prototype) | done |
| 6 | Write questions; save `evaluate.py`; add question-file hash | in progress |
| 7 | Baseline run, go/no-go | next |
| 8 | Experiments via `sweep.py` / `compare.py`: redone top-down on the new dev set (§7 stages 0–3b) | in progress |
| 9 | Reranker | done on the old set (off); re-tested in §7 stage 3 |
| 9a | Local answer judge (`judge.py`), validated against hand reviews (§7) | done: blind check on the first stage-4 run; e4b vs 9b hand tie-break (stage 4) |
| 10 | Generation: answer model, `k_final`, prompt, passage order, URL cleanup, stricter NOT FOUND scoring (§7 stages 4–5) | done: stage 4 (gemma4:e4b, 150, `k_final` 10); stage 5 done: v2 tied (kept v1), v3 list routing, v4 best passage last, v5 link cleanup locked; v6 titles and v7 list counts not kept; after the holdout, v8 (top note for every route) not kept, v9 (top note for fact-routed too) locked; 5c rare-word boost locked (0.05 / 0.01) |
| 11 | Tools, phase A | skipped (§5.9); the list path is v3 |
| 12 | Agent loop, phase B | skipped (§5.9) |
| 13 | Holdout run, write-up, README with a small synthetic notes set | holdout done (48.2% pass@1, §7); README done (2026-12-07); write-up goes in a separate design doc (§10 item 5) |
| 14 | MCP server and skill (§5.10): local-only client chosen; tools, converters for Notion and Day One exports, synthetic-set check | in progress: server, vault index, Day One source and tests built; run on `examples/notes`, a fake Day One and the owner's real Day One journal; closed (§10 item 5): synthetic-set eval, Notion converter and choosing another client not done |
| 15 | Client for the owner: oterm tried; tool-calling models tested (`tool_route_eval.py`); terminal chat `chat.py` and browser page `web.py` call the pipeline on every question, with steps and per-task cost shown (§5.10) | done (2026-12-06) |

No hour estimates: v1's were guesses and the actual path has changed.

## 9. Risks and gotchas

- **Silent truncation.** Mitigated by the token assert in `chunk.py` and the `max_seq_length` print in `embed.py`.
- **Eval contamination.** Early questions were tuned against; use the holdout and keep tuned questions in `dev`.
- **Tiny eval set.** ~20 dev questions cannot detect small differences; per-category rows rest on a handful of questions.
- **Hybrid choice was made by looking at one question.** Re-checked in §7 stage 2: hybrid does not beat dense and is worse on human-written questions, so dense is locked.
- **Quotes crowd results.** In one hybrid run, 5 of 12 slots went to book highlights. `personal`-only fixes this but hides commentary inside tagged notes.
- **Short and junk chunks.** Tiny chunks and URL/table-heavy chunks embed poorly.
- **Small-model limits.** More passages can lower answer quality; citation labels can be wrong; comparing several values is unreliable.
- **Slow thinking mode.** Off by default.
- **MPS quirks.** Set `PYTORCH_ENABLE_MPS_FALLBACK=1` on errors.
- **Memory.** The 4B model needs roughly 3–4 GB; avoid running heavy jobs alongside embedding or generation.
- **Privacy in logs and tools.** IDs, counts and scores only; see section 2.

## 10. Open items

1. **`note_id` has a `raw/` prefix** (e.g. `raw/<name>.md`), which suggests `raw_dir` is one level above where the code was meant to point. **Settled (2026-12-06):** the journal keeps the prefix (changing it would reset every comparison against past runs); the MCP server's ids are relative to the vault, with no prefix.
2. **Housekeeping.** Delete or rename `zz_search.py` (and `diagnose.py`); save `evaluate.py` into `src/journal_rag/`; add the question-file hash to the log; optionally rename the package.
3. **Quote handling.** Decide whether to add a marker on your own commentary inside `#readingHighlights` notes.
4. **Attachments.** Decide later whether PDFs and Word files are worth indexing.
5. **Closed as known limits, not done (owner, 2026-12-07).**
   - *Date paths not scored.* `day`, `last_time_of` / `first_time_of`, and the when / count / did steps (§5.10) were checked by hand and by `tool_route_eval` (routing only); the question set has no date questions, so their answers have no score.
   - *Locks not checked on a second note set.* Every §7 lock was chosen on the owner's journal; no synthetic question set was written to rerun the harness on other notes (§5.10). For anyone else's notes the settings are defaults, not tested results.
   - *Pick and multi-note.* Pick (the latest of several values wins) needs reliable dates within notes (§7 stage 5b); multi-note (combine several notes) is helped by v14's length rule but stays at 3 of 6 routed on dev. Both stay weak.
   - *Not built:* a Notion converter, a test of another local MCP client (LM Studio etc.; the owner uses `chat.py` / `web.py`), the write-up (§11; the owner is writing a separate design doc). The README was rewritten as a user guide the same day; the build timeline moves to the design doc.

## 11. Deliverables

- CLI: `python -m journal_rag.core.search "question"` and `python -m journal_rag.core.generate "question"`.
- `eval/results.csv` with every run, plus the `compare.py` table.
- A short write-up: results table, what helped, what did not, failure analysis by category.
- A README with a small synthetic notes set so someone else can run it (no real notes).
- An MCP server and skill (§5.10), with install steps for an Obsidian vault and converters for Notion and Day One exports.

## 12. Side project: tag suggestions

A diversion from the main plan, after the approach in Vicki Boykis's "Tagging my blog posts with BERTopic and LLMs" (May 2026): cluster the notes into topics, turn the topics into a fixed tag vocabulary by hand, then have a model pick tags for each note from that vocabulary. It does not touch retrieval, the eval, or any §7 stage.

**Decisions**
- **Tags live in a separate file** (`<data>/tags/suggestions.csv`). Nothing writes into the notes; you copy tags into notes by hand. Editing notes changes `embed_text`, the embedding cache key and the eval's gold notes.
- **Tags are not used in retrieval** for now. A tag filter or boost would be a new retrieval experiment (§7), not part of this.
- **Local only (§2).** The post's author pasted cluster output into a hosted chat and ran tagging through a hosted agent; here both steps run through Ollama (`ensure_local`), and Claude Code never sees cluster keywords, labels or suggestions (they are note-derived). The scripts print counts only.
- **BERTopic is a pipeline, not an embedder.** It runs UMAP, HDBSCAN and c-TF-IDF over vectors from any embedder; here it gets the cached `embed_model` vectors (`--embed-model` to try another from stage 1), so nothing is re-embedded.
- **Personal notes only by default**: book highlights would produce topics about the books.
- **Existing tags** are inline `#tags`, not nested. One tag ignores case, `-` and `_` (`#personalFinance` = `#personal-finance`). `#readingHighlights` is the `kind` marker, not a tag. Vocabulary names must work as inline hashtags, so topic names are hyphenated (`home-repair`).
- **The model never sees hashtags**: they are removed from the title and text it reads, so it tags from content alone. That treats tagged and untagged notes alike and keeps it from copying tags in the recall check.

**Steps**
1. `topics.py` **[code written]**: counts existing tags (`hashtags.csv`), then clusters the chunks of the current chunks file (UMAP 5-d, HDBSCAN `min_cluster_size` 15, `min_samples` 5, fixed seed). `judge_model` names each topic from its keywords and the 3 chunks nearest its centre. Writes `topics.csv`, `chunk_topics.parquet` and `vocabulary_draft.yaml` to `<data>/tags/`. The draft starts with existing tags on 3+ notes, merges a topic into the existing tag of the same name, and marks every other topic with `similar_existing` (the existing tag most common in its notes). Topics drawn from fewer than 3 notes are left out of the draft, because overlapping chunks let one long note form a topic by itself.
2. You write `<data>/tags/vocabulary.yaml` from the draft (about 15–30 tags, one level, each with a one-line description; optional `topics:` ids link a tag to clusters).
3. `tag.py` **[code written]**: the tag agent. `llm_model` picks 0–5 tags per note from the vocabulary. It reads the first 1,500 words of the note (hashtags removed). It also gets, as a hint, the tags whose topics hold ≥25% of the note's chunks (`--no-hints` turns this off). Ollama structured output limits the reply to the vocabulary. The script resumes where it stopped. Columns: `existing_tags`, `new_tags` (the suggestions the note lacks, as `#a #b` to paste), and `cluster_tags`, which doubles as a no-LLM baseline.
4. **Check** **[code written]**: existing tags serve as hand labels. `tag.py` reports recall on them, for the agent and for the cluster baseline, overall and per tag in `<out>_recall.csv`. Clustering saw the hashtags (they are in the embedded text), so recall with hints is flattered; run `--no-hints --out suggestions_nohints.csv` for the clean number. **[planned]** Precision cannot come from existing tags (a note may lack a tag that fits). For precision, hand-check the `new_tags` of ~30 notes.

Tested end to end on a synthetic 90-note set only (5 themes recovered; existing tags merged into the draft; ~1.5 s per note with gemma4:e4b).
