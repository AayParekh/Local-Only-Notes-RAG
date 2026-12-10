import argparse
import datetime
import hashlib
import json
import re
import time
from urllib.parse import urlsplit

import ollama

from journal_rag.config import load_config
from journal_rag.core import router
from journal_rag.core.embed import embed_query, load_index
from journal_rag.core.llm import ensure_local
from journal_rag.core.search import search

# Forces the model to use only the passages provided, and to cite them in square brackets with a short quote.
# Say 'NOT FOUND' rather than guess
# KB:SPEC (§5.6) prototype. Known failure modes: more passages can hurt (3 right, 5 hedged, 8 NOT FOUND on one fact question),
# wrong citation numbers, "NOT FOUND" appended to a long answer, partial answers to broad "what did I do" questions.
# KB:TODO (§7 stage 5) generation fix not tried: passage dates for pick, as a new prompt_version.
SYSTEM_V1 = (
    "You answer questions about the user's personal notes. "
    "Use ONLY the numbered passages provided. Do not use outside knowledge.\n"
    "Rules:\n"
    "1. Keep the answer itself under 25 words. The citation numbers and quotes do not count toward the 25.\n"
    "2. After each claim, cite the passage number in square brackets, like [2].\n"
    "3. With each citation, include a short exact quote from that passage "
    'in double quotes, under 12 words, like [2] "exact words from the passage".\n'
    "4. If the passages do not contain the answer, reply with exactly: NOT FOUND\n"
    "5. If passages conflict, say so and cite both. Never guess."
)

# KB:DECISION (§7 stage 5, variant 1) v2 = v1 plus complete answers: v1's 25-word cap fought the list rule (all items = y,
# §5.7) and the owner's review found invented list items. Rules 1-2 are new; 3-6 are v1's 2-5 (3 adds "or list item").
SYSTEM_V2 = (
    "You answer questions about the user's personal notes. "
    "Use ONLY the numbered passages provided. Do not use outside knowledge.\n"
    "Rules:\n"
    "1. If the question has one answer, keep the answer itself under 25 words. "
    "If it asks for several things (a list, all of something, every time something happened), "
    "or its answer needs facts from several passages, give every item the passages state, one per line, "
    "with no word limit. The citation numbers and quotes do not count toward any limit.\n"
    "2. Include only what the passages state. Never add an item that is not in them, even if it seems likely.\n"
    "3. After each claim or list item, cite the passage number in square brackets, like [2].\n"
    "4. With each citation, include a short exact quote from that passage "
    'in double quotes, under 12 words, like [2] "exact words from the passage".\n'
    "5. If the passages do not contain the answer, reply with exactly: NOT FOUND\n"
    "6. If passages conflict, say so and cite both. Never guess."
)

# KB:DECISION (§7 stage 5b) the list path's prompt: v2 padded lists with items from unrelated passages, so the items
# come from the note that holds the list (passage [1], the whole top note) unless another passage clearly continues it.
SYSTEM_LIST = (
    "You answer questions about the user's personal notes. "
    "Use ONLY the numbered passages provided. Do not use outside knowledge.\n"
    "Passage [1] is the note that best matches the question, in full or the part around the best match; "
    "the other passages are shorter excerpts from other places.\n"
    "Rules:\n"
    "1. The question asks for a list. Give every item the passages state as part of that list, one per line. "
    "There is no word limit.\n"
    "2. Take the items from the note that holds the list, usually passage [1]. Add an item from another passage only if "
    "that passage clearly belongs to the same list. Never add an item that is not in the passages.\n"
    "3. After each item, cite the passage number in square brackets, like [1].\n"
    "4. With each citation, include a short exact quote from that passage "
    'in double quotes, under 12 words, like [1] "exact words from the passage".\n'
    "5. If the passages do not contain the answer, reply with exactly: NOT FOUND\n"
    "6. If passages conflict, say so and cite both. Never guess."
)

# KB:SPEC (§7 stage 5, variant 2) v4 = v3 with the passages printed worst first, so the best one sits next to the question.
# Each keeps its number ([1] is still the best), so the prompts and check_citations are unchanged.
# KB:DECISION (§7 stage 5) config `prompt_version` names the whole generation variant (system prompt, routing, context),
# so compare tells stage-5 runs apart. Never edit a version once a run used it; add a new one.
# KB:DECISION (§7 stage 5b) v3 = v1 for every question the router does not call a list; a list gets the whole top note
# as passage [1] (up to list_note_tokens, embedder tokens) on top of the usual k_final chunks, and SYSTEM_LIST.
VARIANTS = {
    "v1": {"system": SYSTEM_V1},
    "v2": {"system": SYSTEM_V2},
    "v3": {"system": SYSTEM_V1, "route": True, "list_system": SYSTEM_LIST, "list_note_tokens": 2000},
}
VARIANTS["v4"] = {**VARIANTS["v3"], "best_last": True}
# KB:SPEC (§7 stage 5, variant 3) v5 = v4 with links cleaned in the passages sent (clean_links). Search and the index
# still see the stored text.
VARIANTS["v5"] = {**VARIANTS["v4"], "clean_links": True}

# KB:SPEC (§7 stage 5, variant 4) v6 = v5 with each passage headed by its note's title, and the prompts told so. The
# owner's review: list replies mixed items from the right list with items from another note's list of the same kind;
# passages were bare text, so the model could not tell the notes apart. The title is the one chunk.py puts in embed_text.
TITLE_RULE = ('Each passage starts with "Note:" and the title of the note it comes from. Passages with different titles '
              "come from different notes, which can hold different lists or events of the same kind: use only the notes "
              "the question is about.\n")
_OPENING = "Do not use outside knowledge.\n"
SYSTEM_V6 = SYSTEM_V1.replace(_OPENING, _OPENING + TITLE_RULE, 1)
SYSTEM_LIST_V6 = SYSTEM_LIST.replace(_OPENING, _OPENING + TITLE_RULE, 1)
TITLE_CHARS = 100   # as chunk.py's header
VARIANTS["v6"] = {**VARIANTS["v5"], "system": SYSTEM_V6, "list_system": SYSTEM_LIST_V6, "titles": True}

# KB:SPEC (§7 stage 5, variant 5) v7 = v5 plus list_items, a tool in code: the owner's review found answers implied by a
# list (a count of listed names; "first" = item 1 of a numbered list). Code counts and numbers the lists of a passage's
# whole note (from notes.parquet: a fact-routed question gets chunks, and a list can span two); the model only picks the
# passage.
# KB:GOTCHA (tests 2026-12-04, made-up notes) under the full answer prompt e4b never called the tool, wherever the rule
# sat (system prompt, its end, the user message), and once copied the rule's example phrase into a quote. Under a short
# prompt of its own it called it for "how many" and "last" and for nothing else (2 of 2 each, <1 s warm). So v7 asks
# twice: a selection call with TOOL_SELECT and the tool offered, then the v5 answer with the results after the passages.
TOOL_SELECT = ("You decide whether a question about a person's notes needs the tool list_items, which counts and numbers "
               "the items of the lists in a passage's note. Call list_items for the passage that holds the list when the "
               "question asks how many, which came first or last, or where something sits in a list. Otherwise reply "
               "with: no tool.")
TOOL_RULE = ('After the passages there may be LIST COUNTS: every bullet and numbered list of the whole note a passage '
             "comes from, its items numbered in order and counted by code. For a question about how many, which came "
             "first or last, or where something sits in a list, answer from them and say what was counted. Such an "
             "answer counts as found in the passages. Cite and quote the passage as usual.\n")
# KB:DECISION (§7 stage 5) v6 was not kept (3 runs 55.2%), so v7 sits on v5 before any run: no titles, no TITLE_RULE.
SYSTEM_V7 = SYSTEM_V1.replace(_OPENING, _OPENING + TOOL_RULE, 1)
SYSTEM_LIST_V7 = SYSTEM_LIST.replace(_OPENING, _OPENING + TOOL_RULE, 1)
LIST_TOOL = {"type": "function", "function": {
    "name": "list_items",
    "description": "The bullet and numbered lists in one passage's note: each list's items, numbered in order, and how many.",
    "parameters": {"type": "object", "required": ["passage"], "properties": {
        "passage": {"type": "integer", "description": "the passage number, e.g. 2 for passage [2]"}}}}}
MAX_TOOL_CALLS = 2    # passages whose notes are listed per question
MAX_TOOL_ITEMS = 200  # item lines shown per tool result; counts are always the full ones
VARIANTS["v7"] = {**VARIANTS["v5"], "system": SYSTEM_V7, "list_system": SYSTEM_LIST_V7, "tools": ["list_items"],
                  "tool_select": TOOL_SELECT, "tool_version": 3}

# KB:SPEC (§7 stage 5, item 9) v8 = v5 with the list path's passage [1] (the top chunk's note, or its window of up to
# list_note_tokens) for every route; questions not routed to list keep SYSTEM_V1. note_check: +3 context recall of 117
# (q15 q54 q56), none lost, ~1.5x the tokens. Written after the holdout, tuned on all questions.
VARIANTS["v8"] = {**VARIANTS["v5"], "note_every_route": True}

# KB:SPEC (§7 stage 5, item 10) v9 = v5 with the top note whole for fact-routed questions only. Chosen from v8's runs on
# the same questions (fact-routed +3.9 net, the three context gains all fact-routed), so it flatters itself by design.
VARIANTS["v9"] = {**VARIANTS["v5"], "note_routes": ("fact",)}

# KB:SPEC (§7 stage 5, item 11, 2026-12-07) v10 = v9 with rule 1 set by the question, not a flat 25 words: the owner's
# journal questions ("what happened on ...", "how was ...") got one true detail of several the passages held (the
# others were among the 10 passages read). Rule 4 asks for one quote per passage, which is all check_citations needs,
# so a passage can carry several sentences. Rule 2 is v2's guard against padding (v2 invented list items).
SYSTEM_V10 = (
    "You answer questions about the user's personal notes. "
    "Use ONLY the numbered passages provided. Do not use outside knowledge.\n"
    "Rules:\n"
    "1. Fit the length to the question. For one fact (a number, name, date, place or yes/no), answer in one sentence "
    "under 25 words. For what happened, how something went, or what someone did or said, tell each thing the "
    "passages say about it, in the order it happened, in at most 5 sentences. "
    "The citation numbers and quotes do not count toward any limit.\n"
    "2. Include only what the passages state. Never add a detail that is not in them, even if it seems likely.\n"
    "3. After each claim, cite the passage number in square brackets, like [2].\n"
    "4. The first time you cite a passage, include a short exact quote from it in double quotes, under 12 words, "
    'like [2] "exact words from the passage". Later claims from the same passage need only the number.\n'
    "5. If the passages do not contain the answer, reply with exactly: NOT FOUND\n"
    "6. If passages conflict, say so and cite both. Never guess."
)
VARIANTS["v10"] = {**VARIANTS["v9"], "system": SYSTEM_V10}
# KB:DECISION (§7 stage 5, item 11) v10 not adopted: judge a tie (-1.1, run 20261207T000718), citation checks 65.6% ->
# 17.8%. Rule 4's "need only the number" read as "quotes optional": cites-without-any-quote replies 18 -> 54 of 90.

# KB:SPEC (§7 stage 5, item 12, 2026-12-07) v11 = v10 with v9's quote rule back word for word ("With each citation,
# include a short exact quote"). It still differs from v9 in two rules, not one: rule 1 (length by question) and rule 2
# (v2's "never add a detail"), which v9 does not have.
SYSTEM_V11 = SYSTEM_V10.replace(
    "4. The first time you cite a passage, include a short exact quote from it in double quotes, under 12 words, "
    'like [2] "exact words from the passage". Later claims from the same passage need only the number.\n',
    "4. With each citation, include a short exact quote from that passage "
    'in double quotes, under 12 words, like [2] "exact words from the passage".\n', 1)
assert SYSTEM_V11 != SYSTEM_V10
VARIANTS["v11"] = {**VARIANTS["v9"], "system": SYSTEM_V11}
# KB:DECISION (§7 stage 5, item 12) v11 not adopted: judge a tie (-1.1, run 20261207T002553), citation checks 54.4%;
# five questions right in all three v9 runs lost in v10 and v11, three of them NOT FOUND over the right passage.

# KB:SPEC (§7 stage 5, item 13, 2026-12-07) v12 = v9's prompt (SYSTEM_V1) with only rule 1 replaced by the length rule.
# No "never add a detail" rule: v10/v11's losses were NOT FOUND replies over the right passage, which it may cause.
V12_RULE_1 = ("1. Fit the length to the question. For one fact (a number, name, date, place or yes/no), answer in one "
              "sentence under 25 words. For what happened, how something went, or what someone did or said, tell "
              "each thing the passages say about it, in the order it happened, in at most 5 sentences. "
              "The citation numbers and quotes do not count toward any limit.\n")
SYSTEM_V12 = SYSTEM_V1.replace(
    "1. Keep the answer itself under 25 words. The citation numbers and quotes do not count toward the 25.\n",
    V12_RULE_1, 1)
assert SYSTEM_V12 != SYSTEM_V1
VARIANTS["v12"] = {**VARIANTS["v9"], "system": SYSTEM_V12}
# KB:DECISION (§7 stage 5, item 13) v12 not adopted: judge a tie (-1.1, run 20261207T144850), citation checks 45.6%.
# Fact-routed 27 -> 24 (q102 q125 q50, lost in v10-v12), opinion-routed 12 -> 15: the length rule helps opinion only.

# KB:SPEC (§7 stage 5, item 14, 2026-12-07) v13 = v9, with v12's prompt for opinion-routed questions only
# (`route_systems`); list-routed ones keep SYSTEM_LIST (no word limit already), the rest SYSTEM_V1.
VARIANTS["v13"] = {**VARIANTS["v9"], "route_systems": {"opinion": SYSTEM_V12}}
# KB:DECISION (§7 stage 5, item 14) v13 adopted 2026-12-07 (config.yaml): dev 62.2 / 63.3 / 61.1% vs v9's 57.8 / 56.7 /
# 64.4%; citation checks 52-56 vs 60-61 of 90 under the current check; owner's replay: opinion-routed 3 better of 4.

# KB:SPEC (§7 stage 5, item 15, 2026-12-07) v14 = v13 with multi-note-routed questions on the length rule too: in the
# owner's replay, 4 of 9 partial answers were multi-note-routed and unchanged under v13 (v9's prompt for them).
VARIANTS["v14"] = {**VARIANTS["v9"], "route_systems": {"opinion": SYSTEM_V12, "multi-note": SYSTEM_V12}}
# KB:DECISION (§7 stage 5, item 15) v14 adopted 2026-12-07 (config.yaml): dev 64.4 / 64.4 / 62.2% vs v13's 62.2 / 63.3 /
# 61.1%, multi-note-routed unchanged (3 of 6); owner's replay: multi-note-routed 5 better of 5 (v13: 0 / 4 / 1).


def variant(cfg):
    version = cfg["prompt_version"]
    if version not in VARIANTS:
        raise SystemExit(f"prompt_version {version!r} is not defined in generate.VARIANTS ({', '.join(VARIANTS)})")
    return VARIANTS[version]


def variant_sha(cfg):
    """Fingerprint of the generation variant, for evaluate's resume check. A plain prompt hashes as its text alone
    (v1's fingerprint is unchanged since before VARIANTS); a routed one includes its settings and the router prompt."""
    v = variant(cfg)
    if set(v) == {"system"}:
        text = v["system"]
    else:
        text = json.dumps(v, sort_keys=True) + router.PROMPT_SHA
    return hashlib.sha256(text.encode()).hexdigest()[:12]

# KB:DECISION (§5.6) length is limited by the prompt (rule 1: answer under 25 words, citations not counted), because the model
# can plan for it. The token cap below is only a guard against a runaway reply, set high so it never cuts a normal answer's
# citations (25 words plus ten cited quotes is ~300 tokens; a v2 list of 20 cited items ~600). A reply that hits it is
# flagged (CUT_OFF), never silently scored.
# KB:LIMIT in v1, rule 1 also caps list and multi-note answers at 25 words; v2 lifts it for them (watch `truncated`).
# Thinking mode spends the cap on thinking, so it gets more.
# KB:DECISION thinking cap 4096: the longest prompt (list path, ~3,500) plus 4096 still fits num_ctx 8192.
# KB:LIMIT too low for lfm3:1.7b: ~a third of its replies on the real questions hit it and came out empty (§7 LFM trial).
ANSWER_TOKEN_CAP = 1024
THINK_TOKEN_CAP = 4096
# KB:GOTCHA a stalled model (e.g. swapping on a full 16 GB laptop) hangs ollama.chat forever without a timeout. A normal reply
# takes ~20 s; the timeout covers the whole reply because it is not streamed.
REQUEST_TIMEOUT_S = 180
CUT_OFF = "reply cut off at"   # start of the problem text; evaluate.py matches on it to record `truncated`
_client = None


def client():
    global _client
    if _client is None:
        _client = ollama.Client(timeout=REQUEST_TIMEOUT_S)
    return _client


_local_models = set()   # names already checked, so a run asks Ollama once


def check_local(model):
    """Exit unless `model` is an installed Ollama model that runs on this laptop."""
    # KB:PRIVACY (§2) the answer and router prompts hold question and note text. answer_question calls this before either
    # is sent; evaluate and main also call it first, to fail before the slow loading.
    # KB:LIMIT checks the model, not the server: an OLLAMA_HOST that points at another machine is not caught.
    if model not in _local_models:
        ensure_local(client(), model)
        _local_models.add(model)


# A citation is [2] or a group [2, 5]; CITE matches one followed by a quote, [2] "exact words from the passage",
# capturing the number(s) and the quoted text. The quote must be at least 8 characters, to avoid matching empty quotes
# or very short phrases.
# KB:DECISION (2026-12-07) groups count as citing each number (mcp_server already read them so). Before this, the
# check read only [n]: a reply citing only [2, 5] failed as "no citations", and a group was never checked for range
# or quotes. A scoring change: citations_ok of runs before it used the old reading (audit_replies re-checks a run).
GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
CITE = re.compile(r'\[(\d+(?:\s*,\s*\d+)*)\]\s*"([^"]{8,})"')


def numbers(group):
    """The passage numbers in a citation's captured group: "2, 5" -> [2, 5]."""
    return [int(n) for n in group.split(",")]

# Turns curly quotes into straight ones. Applied to both the answer and the passages before comparing them.
_QUOTES = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'"})

# Lowercases and normalizes whitespace and quotes. Used to check that quoted phrases are actually in the cited passages.
def norm(s):
    return " ".join(s.translate(_QUOTES).lower().split())

# Labels the chunks with numbers, and builds a prompt for the LLM that includes the question and the numbered passages.
def build_prompt(question, passages, best_last=False, labels=None):
    """`labels`, if given, are put after each passage's number (date_label); the passages themselves are unchanged."""
    blocks = [f"[{n}] {labels[n - 1] if labels else ''}{text}" for n, text in enumerate(passages, 1)]
    if best_last:   # print order only; the numbers stay with their passages
        blocks.reverse()
    return "PASSAGES\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"

def date_label(day):
    """The label a passage from a note dated `day` (YYYY-MM-DD, or "") gets in a dated prompt."""
    if not day:
        return "(undated) "
    return f"(dated {day}, a {datetime.date.fromisoformat(day).strftime('%A')}) "


# Flags an answer with problems, such as citing a passage that doesn't exist, or quoting text that isn't in the cited passage.
# Each citation must be followed by a short quote from the cited passage. If the answer says NOT FOUND, it is allowed to have no citations.
# KB:LIMIT (§5.6) a pass means "no obvious fabrication", not "the answer is right". "NOT FOUND" plus citations is not special-cased.
def check_citations(answer, passages):
    """Return a list of problems. An empty list means the checks passed."""
    a = answer.translate(_QUOTES)
    labels = [n for g in GROUP.findall(a) for n in numbers(g)]
    if "NOT FOUND" in a.upper() and not labels:
        return []
    if not labels:
        return ["no citations"]
    problems = []
    valid = {n for n in labels if 1 <= n <= len(passages)}
    for n in sorted(set(labels) - valid):
        problems.append(f"cites [{n}] but only {len(passages)} passages exist")
    pairs = [([n for n in numbers(g) if n in valid], q) for g, q in CITE.findall(a)]
    # a quote after a group covers the group's passages that hold it; one that is in none of them covers the group
    # (so it is reported once, as not in the passage, as for a single citation)
    quoted = set()
    for ns, q in pairs:
        holding = [n for n in ns if norm(q) in norm(passages[n - 1])]
        quoted.update(holding or ns)
    for n in sorted(valid - quoted):
        problems.append(f"[{n}] has no quote right after it")
    for ns, q in pairs:
        if ns and not any(norm(q) in norm(passages[n - 1]) for n in ns):
            problems.append(f"quote after [{', '.join(map(str, ns))}] is not in passage {' or '.join(map(str, ns))}")
    return problems

# Image links: Obsidian ![[file.png]] (not ![[Another note]]) and markdown ![alt](target).
_IMAGE = re.compile(r"!\[\[[^\]]*\.(?:png|jpe?g|gif|webp|heic|svg|bmp|tiff?)(?:\|[^\]]*)?\]\]"
                    r"|!\[[^\[\]]*\]\((?:[^()\n]|\([^()\n]*\))*\)", re.I)
# [visible text](target); the target has no spaces but may hold one level of parentheses.
_LINK = re.compile(r"\[([^\[\]]*)\]\((?:[^()\s]|\([^()\s]*\))+\)")
_URL = re.compile(r'https?://[^\s<>\[\]"]+')


def _site(m):
    """A web address cut to its site name, keeping the sentence punctuation after it."""
    url, tail = m[0], ""
    while url[-1] in ".,;:!?'" or (url[-1] == ")" and url.count("(") < url.count(")")):
        url, tail = url[:-1], url[-1] + tail
    return urlsplit(url).netloc.removeprefix("www.") + tail


def clean_links(text):
    """Passage text without image links, with markdown links cut to their visible text and bare web addresses to the
    site name."""
    # KB:LIMIT a question that asks for a link itself cannot be answered from cleaned text: only the site name is left.
    return _URL.sub(_site, _LINK.sub(r"\1", _IMAGE.sub("", text)))


# A list item: bullet (-, *, +) or number (1. or 1)), optionally a checkbox, then the item text.
_ITEM = re.compile(r"^(\s*)(?:[-*+]|\d{1,3}[.)])\s+(?:\[[ xX]\]\s+)?(\S.*)$")


def find_lists(text):
    """The markdown lists in a text, in order, as {"before": the last other line above it, "items": [...]}. Items are
    lines at the first item's indent; deeper ones are sub-items and are not counted. Blank lines do not end a list
    (notes and joined chunks put them between items); any other line does."""
    # KB:LIMIT only lists written as lists: names in one comma-separated sentence are not counted, and a passage that
    # is a chunk may hold only part of a list (the tool says counts cover the passage only).
    lists, cur, indent, last = [], None, 0, ""
    for line in text.splitlines():
        m = _ITEM.match(line)
        if m:
            depth = len(m[1].expandtabs(4))
            if cur is None:
                cur, indent = {"before": last, "items": []}, depth
                lists.append(cur)
            if depth <= indent:
                cur["items"].append(m[2].strip())
        elif line.strip():
            cur, last = None, line.strip()
    return lists


_notes = {}


def whole_note(cfg, note_id, clean=False):
    """A note's original text, from ingest's notes.parquet (not rebuilt from chunks: chunk overlap can fall inside a
    paragraph, which join_chunks does not undo, and a list would count twice); links cleaned for a clean_links variant."""
    path = cfg["processed_dir"] / "notes.parquet"
    if path not in _notes:
        import pandas as pd  # lazy: only a tool variant needs it here
        df = pd.read_parquet(path, columns=["note_id", "text"])
        _notes[path] = dict(zip(df["note_id"], df["text"]))
    text = _notes[path].get(note_id, "")
    return clean_links(text) if clean else text


def list_items(passages, notes, note_text, n):
    """The list_items tool's result for passage n (1-based), as text for the model: every list of the passage's whole
    note (note_text(note_id) gives it), lists that share items with the passage marked. Item lines are capped at
    MAX_TOOL_ITEMS in all; counts are always full."""
    if not isinstance(n, int) or not 1 <= n <= len(passages):
        return f"There is no passage [{n}]; the passages are numbered 1 to {len(passages)}."
    lists = find_lists(note_text(notes[n - 1]))
    if not lists:
        return f"The note passage [{n}] comes from has no bullet or numbered list."
    in_passage = {item for lst in find_lists(passages[n - 1]) for item in lst["items"]}
    out = [f"The note passage [{n}] comes from has {len(lists)} list{'s' if len(lists) > 1 else ''}."]
    shown = 0
    for k, lst in enumerate(lists, 1):
        head = f' after the line "{lst["before"][:80]}"' if lst["before"] else ""
        mark = f" (part of it is in passage [{n}])" if in_passage & set(lst["items"]) else ""
        out.append(f"List {k}{head}: {len(lst['items'])} items{mark}")
        room = max(0, MAX_TOOL_ITEMS - shown)
        out += [f"  {j}. {item[:120]}" for j, item in enumerate(lst["items"][:room], 1)]
        shown += min(room, len(lst["items"]))
        if len(lst["items"]) > room:
            out.append(f"  ... and {len(lst['items']) - room} more")
    return "\n".join(out)


def _passage_number(value):
    try:
        return int(str(value).strip().strip("[]"))
    except ValueError:
        return value


def join_chunks(texts):
    """Chunks of one note, in order, as one text. Consecutive chunks share whole trailing units (§5.2 overlap), so the
    longest run of paragraphs that ends one chunk and starts the next is kept once."""
    out = texts[0].split("\n\n")
    for t in texts[1:]:
        parts = t.split("\n\n")
        k = next((k for k in range(min(len(out), len(parts)), 0, -1) if out[-k:] == parts[:k]), 0)
        out += parts[k:]
    return "\n\n".join(out)


def note_window(chunks, hit, max_tokens):
    """(text, chunk rows) of the hit's whole note, or, for a long note, the run of its chunks around the hit that fits
    in max_tokens (embedder tokens, chunk n_tokens). Grows one chunk at a time, after the hit first, then before it."""
    nid = chunks.at[hit, "note_id"]
    rows = sorted(chunks.index[chunks["note_id"] == nid], key=lambda i: int(chunks.at[i, "chunk_id"].rsplit("#", 1)[1]))
    at = rows.index(hit)
    lo, hi, used = at, at + 1, int(chunks.at[hit, "n_tokens"])
    while True:
        grew = False
        for side in ("after", "before"):
            i = hi if side == "after" else lo - 1
            if 0 <= i < len(rows) and used + int(chunks.at[rows[i], "n_tokens"]) <= max_tokens:
                used += int(chunks.at[rows[i], "n_tokens"])
                hi, lo = (hi + 1, lo) if side == "after" else (hi, lo - 1)
                grew = True
        if not grew:
            break
    window = rows[lo:hi]
    return join_chunks([chunks.at[i, "text"] for i in window]), window


_router_state = {"think_arg": True}


def assemble_context(cfg, chunks, hits, label):
    """(system prompt, passages, note_id of each passage) for a router label ("" when not routed). Not list: the
    variant's prompt and the ranked chunks. List (routed variants only): the top hit's note (or the window around it)
    as passage [1], then the ranked chunks not already inside it, and the list prompt. The top k_final chunks are
    always all sent, in or after [1]. A clean_links variant cleans the passages after the note window is built; a
    titles variant then heads each with "Note: <title>". Deterministic, so audit_replies.py rebuilds a saved reply's
    passages with it."""
    v = variant(cfg)
    system, passages, notes = _select_passages(v, chunks, hits, label)
    return system, *_finish_passages(v, chunks, passages, notes)


def _finish_passages(v, chunks, passages, notes):
    """The variant's text changes to passages already chosen: link cleanup, then note titles."""
    if v.get("clean_links"):
        passages = [clean_links(p) for p in passages]
    if v.get("titles"):
        titles = dict(zip(chunks["note_id"], chunks["title"]))
        passages = [f"Note: {str(titles[n])[:TITLE_CHARS]}\n{p}" if str(titles[n]).strip() else p
                    for n, p in zip(notes, passages)]
    return passages, notes


# KB:SPEC gold-context mode (evaluation only, `gold_context` in config.yaml): the question's gold notes replace
# retrieval, so the score is what the answer model reaches when handed the right notes; the gap to a normal run is
# what retrieval loses. Router, system prompt and text cleanup stay the variant's.
# KB:DECISION each note whole, or its window around the chunk nearest the question (dense score), up to
# GOLD_NOTE_TOKENS (the list path's 2,000); all gold notes together at most GOLD_TOTAL_TOKENS, split evenly, so the
# prompt fits num_ctx 8192 with the system prompt and the 1,024-token reply cap.
# KB:LIMIT a window can miss the answer in a long note, and window sizes are in embedder tokens (chunk n_tokens,
# titles and overlap included, so they overcount). `gold_cut` per reply says where a note was not sent whole.
GOLD_NOTE_TOKENS = 2000
GOLD_TOTAL_TOKENS = 5000


def gold_passages(chunks, vecs, qvec, gold_ids):
    """(passages, note ids, cut) with each gold note as one passage, in answer_note_ids order. cut is True when any
    note was sent as a window rather than whole."""
    cap = min(GOLD_NOTE_TOKENS, GOLD_TOTAL_TOKENS // max(len(gold_ids), 1))
    passages, notes, cut = [], [], False
    for nid in gold_ids:
        rows = chunks.index[chunks["note_id"] == nid]
        if not len(rows):
            raise ValueError(f"gold note {nid!r} has no chunks in the index")
        best = rows[int((vecs[rows] @ qvec).argmax())]
        text, window = note_window(chunks, best, cap)
        cut |= len(window) < len(rows)
        passages.append(text)
        notes.append(nid)
    return passages, notes, cut


def system_for(v, label):
    """The variant's system prompt for a router label: the list prompt, a route_systems entry, else its default."""
    if label == "list" and v.get("route"):
        return v["list_system"]
    return v.get("route_systems", {}).get(label, v["system"])


def _select_passages(v, chunks, hits, label):
    is_list = label == "list" and v.get("route")
    if not hits or not (is_list or v.get("note_every_route") or label in v.get("note_routes", ())):
        return system_for(v, label), [chunks.at[i, "text"] for i, _ in hits], [chunks.at[i, "note_id"] for i, _ in hits]
    # KB:LIMIT the list path trusts the top chunk's note to hold the list (MRR ~0.83 at the note level); if the list sits
    # in the second note, it is still sent as ordinary chunks, as in v1.
    note_text, window = note_window(chunks, hits[0][0], v["list_note_tokens"])
    inside = set(window)
    rest = [i for i, _ in hits if i not in inside]
    return (system_for(v, label), [note_text, *(chunks.at[i, "text"] for i in rest)],
            [chunks.at[hits[0][0], "note_id"], *(chunks.at[i, "note_id"] for i in rest)])


def build_context(question, cfg, chunks, hits):
    """(system prompt, passages, route, note_id of each passage): asks the router when the variant routes, then
    assemble_context."""
    label = ""
    if variant(cfg).get("route") and hits:
        label = router.route(client(), cfg["llm_model"], question, _router_state)
    system, passages, notes = assemble_context(cfg, chunks, hits, label)
    return system, passages, label, notes


def model_params_b(name):
    """The answer model's parameter count in billions, from `ollama show` (e.g. "8.1B" -> 8.1), or None."""
    # KB:GOTCHA gemma4:e4b reports 8.1B: "e4b" is 4B *effective* (per-layer embeddings), the full count is what loads.
    try:
        m = re.fullmatch(r"([\d.]+)\s*([MB])", (client().show(name).details.parameter_size or "").strip().upper())
    except Exception:   # Ollama not running, or no such model
        return None
    return None if m is None else float(m[1]) * (1e-3 if m[2] == "M" else 1)


def reply_stats(r, started):
    """Speed and token counts of one answer, from Ollama's reply metadata (ns durations) and the wall clock."""
    # KB:GOTCHA prompt_tokens is what Ollama evaluated: a prompt prefix still in its KV cache (the shared system prompt)
    # is not re-counted, so it can read low after the first question. Reply tokens include thinking when think=True.
    # wall_s covers search, the router call (v3) and generation; the router's own tokens are not counted.
    ns = lambda key: (r.get(key) or 0) / 1e9
    return dict(wall_s=time.perf_counter() - started, gen_s=ns("eval_duration"), load_s=ns("load_duration"),
                prompt_tokens=r.get("prompt_eval_count") or 0, reply_tokens=r.get("eval_count") or 0)


# Answer the question using the passages, and check that the citations are valid. Returns the answer text, the hits
# (index and score), the passages sent, a list of problems with the citations, the router's label ("" if not routed),
# and the reply's stats: speed and token counts (reply_stats) plus `thinking`, the thinking text ("" when think is off),
# and `notes`, the note_id of each passage sent (the MCP server maps citation numbers to notes with it).
# dated=True labels each passage in the prompt with its note's date (date_label); used when notes were picked by date.
# KB:GOTCHA (2026-12-10, made-up notes, gemma4:e4b, 3 runs each) "what did I do last Monday?" over that Monday's notes:
# NOT FOUND 3/3 with undated passages, even with the date spelt out in the question or a line saying every passage is
# from that day; answered 3/3 once each passage carried "(dated 2026-12-07, a Monday)". Not run through the evals.
def answer_question(question, cfg, model, chunks, vecs, kinds=None, think=False,
                    k=None, chunk_ids=None, gold_ids=None, dated=False):
    check_local(cfg["llm_model"])
    started = time.perf_counter()
    v = variant(cfg)
    gold_cut = False
    if gold_ids is not None:   # gold-context mode: no search; the gold notes are the passages
        hits = []
        label = router.route(client(), cfg["llm_model"], question, _router_state) if v.get("route") else ""
        system = system_for(v, label)
        passages, notes, gold_cut = gold_passages(chunks, vecs, embed_query(model, question, cfg["embed_model"]),
                                                  gold_ids)
        passages, notes = _finish_passages(v, chunks, passages, notes)
        return _answer(question, cfg, think, started, v, system, passages, notes, label, hits, gold_cut,
                       dates(chunks) if dated else None)
    # KB:GOTCHA chunk_ids bypasses retrieval (debugging aid, `--chunk-ids`); it ignores kinds and k.
    # If the keyword is in other chunks of the hit's note but not the one sent, search ranked the note right and generation got the wrong
    # piece. If the keyword is in the chunk sent and the model still says NOT FOUND, the problem is the prompt or model; try --think.
    if chunk_ids:
        pos ={cid: i for i, cid in enumerate(chunks["chunk_id"])}
        hits = [(pos[c], 0.0) for c in chunk_ids]
    else:
        hits = search(question, cfg, model, chunks, vecs,
                      top_k=k or cfg["k_final"], kinds=kinds, collapse=False)
    system, passages, label, notes = build_context(question, cfg, chunks, hits)
    return _answer(question, cfg, think, started, v, system, passages, notes, label, hits, gold_cut,
                       dates(chunks) if dated else None)


def dates(chunks):
    """{note_id: its date, "" if undated}."""
    return dict(zip(chunks["note_id"], chunks["date"]))


def _answer(question, cfg, think, started, v, system, passages, notes, label, hits, gold_cut, note_dates=None):
    """The model calls, citation check and stats, once the passages are chosen (answer_question's return value).
    note_dates ({note_id: date}): label each passage with its note's date."""
    cap = THINK_TOKEN_CAP if think else ANSWER_TOKEN_CAP
    labels = [date_label(note_dates.get(n, "")) for n in notes] if note_dates is not None else None
    prompt = build_prompt(question, passages, v.get("best_last", False), labels)
    replies, calls, results = [], [], []
    if v.get("tools"):
        # KB:DECISION (§7 v7) the selection call: temperature 0, no thinking, the tool offered; its calls run in code.
        # Only tool names and passage numbers are kept (`tools` in the answers file).
        sel = client().chat(model=cfg["llm_model"], tools=[LIST_TOOL], think=False,
                            messages=[{"role": "system", "content": v["tool_select"]}, {"role": "user", "content": prompt}],
                            options={"temperature": 0.0, "num_ctx": 8192, "num_predict": 128})
        replies.append(sel)
        for c in (sel["message"].get("tool_calls") or [])[:MAX_TOOL_CALLS]:
            name, n = c.function.name, _passage_number((c.function.arguments or {}).get("passage"))
            calls.append(f"{name}:{n}")
            results.append(list_items(passages, notes, lambda nid: whole_note(cfg, nid, v.get("clean_links", False)), n)
                           if name == "list_items" else f"There is no tool named {name}.")
    if results:
        prompt += "\n\nLIST COUNTS (counted by code)\n\n" + "\n\n".join(results)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    r = client().chat(
        model=cfg["llm_model"], messages=messages,
        # KB:GOTCHA think=False by default (§5.6): thinking mode ran >5 minutes and spun up the fans. Only enable for a specific experiment.
        options={"temperature": 0.1, "num_ctx": 8192, "num_predict": cap}, # num_predict = cap on generated tokens. temperature = 0.1 means the model will be more deterministic and less random. num_ctx = 8192 means the model can use up to 8192 tokens of context, which is enough for the passages and the question.
        think=think,
    )
    replies.append(r)
    content = r["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip() # remove the thinking text if present
    # KB:PRIVACY thinking quotes the passages: evaluate saves it with the reply in the private data folder; never print it
    # or put it in eval/. It is not part of the reply, so the citation check, judge and review sheet do not see it.
    # Ollama returns it apart from the content; a model that writes <think> tags into the content is covered too.
    thought = [*(x["message"].get("thinking") or "" for x in replies), *re.findall(r"<think>(.*?)</think>", content, flags=re.S)]
    thinking = "\n\n".join(t.strip() for t in thought if t.strip())
    # KB:GOTCHA lfm3:1.7b with think=False reasons aloud in the reply, untagged, so the line above misses it, and quotes
    # before [n]; its v3 runs 20261202T114313-123447 scored drafts. Run it with `think: true`
    # (the thinking stays out of the reply).
    # a date label is part of what the model was shown: a quote of it ("dated 2026-11-03, a Tuesday") is not flagged
    problems = check_citations(text, [lab + t for lab, t in zip(labels, passages)] if labels else passages)
    if r.get("done_reason") == "length":   # ollama stopped it at num_predict, so the reply may end mid-sentence or mid-quote
        problems.append(f"{CUT_OFF} {cap} tokens")
    # speed and tokens summed over the selection call and the answer; done_reason is the answer's
    total = {key: sum(x.get(key) or 0 for x in replies)
             for key in ("eval_duration", "load_duration", "prompt_eval_count", "eval_count")}
    return text, hits, passages, problems, label, {**reply_stats(total, started), "thinking": thinking,
                                                    "tool_calls": len(calls), "tools": " ".join(calls),
                                                    "gold_cut": gold_cut, "notes": notes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--kinds", nargs="*", default=None)
    ap.add_argument("--chars", type=int, default=200)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--chunk-ids", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config()
    check_local(cfg["llm_model"])
    model, chunks, vecs = load_index(cfg)
    text, hits, passages, problems, label, stats = answer_question(
        args.question, cfg, model, chunks, vecs, args.kinds, args.think, args.k, args.chunk_ids)

    print("\nANSWER\n" + text)
    print("\nCITATION CHECK: " + ("passed" if not problems else "FLAGGED"))
    for p in problems:
        print("  -", p)
    # KB:PRIVACY (§2) the answer and titles always print; use --chars 0 to hide passage text before pasting output anywhere.
    print(f"\nPROMPT VERSION: {cfg['prompt_version']}" + (f", routed as {label}" if label else ""))
    print(f"PASSAGES SENT: {len(passages)}" + (f"; tool calls: {stats['tools']}" if stats["tools"] else ""))
    print(f"TIME: {stats['wall_s']:.1f} s ({stats['load_s']:.1f} s loading the model); "
          f"{stats['prompt_tokens']} prompt tokens, {stats['reply_tokens']} reply tokens")
    shown = hits
    if label == "list" or variant(cfg).get("note_every_route") or label in variant(cfg).get("note_routes", ()):   # passage [1] is the top hit's note (or the window around it); the rest are the other ranked chunks
        row = chunks.loc[hits[0][0]]
        print(f"[1] note of the top hit, {len(passages[0].split())} words | {row['kind']} | {row['title']}")
        print("    " + " ".join(passages[0].split())[:args.chars])
        clean = clean_links if variant(cfg).get("clean_links") else str
        shown = [(i, s) for i, s in hits if any(p.endswith(clean(chunks.at[i, "text"])) for p in passages[1:])]
    for n, ((i, score), text_) in enumerate(zip(shown, passages[len(passages) - len(shown):]), len(passages) - len(shown) + 1):
        row = chunks.loc[i]
        print(f"[{n}] {score:.3f} | {row['kind']} | chunk #{row['chunk_id'].split('#')[-1]} | {row['title']}")
        print("    " + " ".join(text_.split())[:args.chars])


if __name__ == "__main__":
    main()