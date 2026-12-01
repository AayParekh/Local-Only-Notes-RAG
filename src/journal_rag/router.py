"""router.py - label a question's type from its text alone (spec §7 stage 5b). Used by generate.py's routed prompt
versions and checked against your categories by route_check.py."""
import hashlib
import json

from journal_rag.suggest_questions import ask

# KB:SPEC (§5.7) the router's labels are the answerable categories; unanswerable is decided by the notes, not the question.
LABELS = ("fact", "pick", "list", "multi-note", "opinion")
TEMPERATURE = 0.0
ATTEMPTS = 2   # a reply that is not valid JSON with a known label is asked once more, then ""

# KB:DECISION the definitions say what the question asks for, not where the answer sits in the notes (§5.7 defines list
# and multi-note by the notes), because the router sees the question only. Where the two differ is what route_check measures.
# KB:LIMIT (§7 route_check, 2026-12-01) reliable for list (90%) and opinion (93%) only; pick (7%) and multi-note (0%) are
# properties of the notes, so only the list label drives a path. Edits change PROMPT_SHA and need a new route_check run.
SYSTEM = """You sort questions that a person asks about their own private notes (a journal, logs, lists, ideas).
You see only the question. Pick the one type that best describes what the question asks for:

fact - one specific value or detail: a number, name, date, place, amount or setting.
pick - one item chosen among several occurrences: the latest, first, most recent, heaviest, best, longest, current one.
list - several items that belong together: all the things in a routine, plan, set, collection or list.
multi-note - an answer that combines things written at different times or places: a comparison, a change over time,
    a count of how often something happened, or facts that must be put together.
opinion - what the person thought, felt, believed, preferred or concluded about something.

Reply with JSON only."""

SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": list(LABELS)}}, "required": ["label"]}
PROMPT_SHA = hashlib.sha256((SYSTEM + json.dumps(SCHEMA)).encode()).hexdigest()[:12]


def route(client, model, question, state):
    """The model's label for one question, or "" after ATTEMPTS replies that do not parse.
    state: {"think_arg": True}, shared across calls (suggest_questions.ask drops `think` for models without it)."""
    for _ in range(ATTEMPTS):
        raw = ask(client, model, SYSTEM, f"QUESTION: {question}", state, schema=SCHEMA, temperature=TEMPERATURE)
        try:
            label = str(json.loads(raw).get("label", "")).strip().lower()
        except json.JSONDecodeError:
            continue
        if label in LABELS:
            return label
    return ""
