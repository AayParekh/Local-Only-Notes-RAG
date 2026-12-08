"""scoring.py - the phrase score of one reply, shared by evaluate.py and review_answers.py (no model, no torch)."""
from journal_rag.evals.prep_questions import KEY_SEP, UNANSWERABLE
from journal_rag.evals.textnorm import phrase_in


def split_phrases(cell):
    """The non-empty |-separated phrases of a key_phrases (or legacy expected_answer) cell."""
    return [k for k in str(cell).split(KEY_SEP) if k.strip()]


# True / False, or None for a judge-only question (answerable, no key phrases): only judge.py can score it.
# KB:DECISION (§5.7) judge-only questions test answers the notes never state word for word (inferred, summarised,
# paraphrased); the phrase score and context recall skip them, recall@5 still counts them.
def answer_ok(reply, category, keys):
    # KB:LIMIT "NOT FOUND" anywhere counts as a decline: a hedged reply ("NOT FOUND (but ...) the answer is X", lfm3:1.7b
    # with think off) fails an answerable question with the answer in it and passes an unanswerable one.
    not_found = "NOT FOUND" in reply.upper()
    if category == UNANSWERABLE:
        return not_found
    if not keys:
        return None
    return not not_found and all(phrase_in(k, reply) for k in keys)
