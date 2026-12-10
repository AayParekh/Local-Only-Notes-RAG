"""Citation check, passage cleanup and context assembly (no model calls)."""
import pandas as pd

from journal_rag.core.generate import (
    assemble_context,
    build_prompt,
    check_citations,
    clean_links,
    find_lists,
    join_chunks,
    note_window,
    system_for,
    SYSTEM_LIST,
    SYSTEM_V1,
    SYSTEM_V10,
    SYSTEM_V11,
    SYSTEM_V12,
    VARIANTS,
)

PASSAGES = ["Squat 100 kg for five reps.", "Bench press 70 kg."]


# --- citation check ---------------------------------------------------------------------------------------------

def test_valid_citation_passes():
    assert check_citations('You squat 100 kg [1] "Squat 100 kg for five reps".', PASSAGES) == []


def test_quote_match_ignores_case_whitespace_and_curly_quotes():
    assert check_citations("Bench is 70 kg [2] “bench   PRESS 70 kg”.", PASSAGES) == []


def test_plain_not_found_passes():
    assert check_citations("NOT FOUND", PASSAGES) == []


def test_answer_without_citations_fails():
    assert check_citations("You squat 100 kg.", PASSAGES) == ["no citations"]


def test_citing_a_missing_passage_fails():
    problems = check_citations('Yes [3] "Squat 100 kg for five reps".', PASSAGES)
    assert problems == ["cites [3] but only 2 passages exist"]


def test_citation_without_quote_fails():
    assert check_citations("You squat 100 kg [1].", PASSAGES) == ["[1] has no quote right after it"]


def test_invented_quote_fails():
    problems = check_citations('You squat 120 kg [1] "Squat 120 kg for five reps".', PASSAGES)
    assert problems == ["quote after [1] is not in passage 1"]


def test_quote_from_the_wrong_passage_fails():
    problems = check_citations('Bench is 70 kg [1] "Bench press 70 kg".', PASSAGES)
    assert problems == ["quote after [1] is not in passage 1"]


def test_quotes_under_8_characters_count_as_missing():
    # KB:LIMIT documented checker behaviour: a one-word list item quoted as itself is "no quote".
    assert check_citations('A tent [1] "tent".', ["Packed a tent."]) == ["[1] has no quote right after it"]


# --- prompt and passage text -------------------------------------------------------------------------------------

def test_best_last_reverses_print_order_but_keeps_numbers():
    prompt = build_prompt("Q?", ["best", "second", "third"], best_last=True)
    assert prompt.index("[3] third") < prompt.index("[2] second") < prompt.index("[1] best")
    assert prompt.endswith("QUESTION: Q?")


def test_date_labels_go_after_the_number():
    from journal_rag.core.generate import date_label
    assert date_label("2026-12-07") == "(dated 2026-12-07, a Monday) " and date_label("") == "(undated) "
    prompt = build_prompt("Q?", ["one", "two"], labels=[date_label("2026-12-07"), date_label("")])
    assert "[1] (dated 2026-12-07, a Monday) one" in prompt and "[2] (undated) two" in prompt
    assert build_prompt("Q?", ["one"]) == "PASSAGES\n\n[1] one\n\nQUESTION: Q?"   # no labels: unchanged


def test_clean_links():
    text = ("See ![[photo.png]] and ![alt](img/pic.jpg). Read [the guide](https://ex.com/a_(b)) "
            "or https://www.example.com/path/page. Keep ![[Another note]].")
    assert clean_links(text) == ("See  and . Read the guide or example.com. Keep ![[Another note]].")


def test_find_lists_counts_top_level_items_only():
    text = "Packing list\n- tent\n  - poles\n- [x] stove\n\n- map\nThen prose.\n1. first\n2) second"
    lists = find_lists(text)
    assert lists == [{"before": "Packing list", "items": ["tent", "stove", "map"]},
                     {"before": "Then prose.", "items": ["first", "second"]}]


def test_join_chunks_keeps_overlap_once():
    assert join_chunks(["A\n\nB", "B\n\nC", "C\n\nD"]) == "A\n\nB\n\nC\n\nD"
    assert join_chunks(["A", "B"]) == "A\n\nB"


# --- context assembly by route ------------------------------------------------------------------------------------

def long_note():
    """One note in four chunks of 100 tokens, sharing one paragraph each, plus a chunk from another note."""
    texts = ["P0\n\nP1", "P1\n\nP2", "P2\n\nP3 see [site](https://ex.com/x)", "P3 see [site](https://ex.com/x)\n\nP4",
             "Other note."]
    return pd.DataFrame({
        "chunk_id": [f"raw/long.md#{i}" for i in range(4)] + ["raw/other.md#0"],
        "note_id": ["raw/long.md"] * 4 + ["raw/other.md"],
        "title": ["Long"] * 4 + ["Other"],
        "text": texts,
        "n_tokens": [100] * 5,
    })


def test_note_window_grows_around_hit_within_budget():
    chunks = long_note()
    text, window = note_window(chunks, 1, 250)
    assert window == [1, 2]
    assert text == "P1\n\nP2\n\nP3 see [site](https://ex.com/x)"


def test_note_window_whole_note_when_it_fits():
    _, window = note_window(long_note(), 2, 2000)
    assert window == [0, 1, 2, 3]


def test_list_route_sends_top_note_first_then_other_chunks():
    chunks = long_note()
    hits = [(1, 0.9), (4, 0.8), (2, 0.7)]
    system, passages, notes = assemble_context({"prompt_version": "v5"}, chunks, hits, "list")
    assert system == SYSTEM_LIST
    assert passages == ["P0\n\nP1\n\nP2\n\nP3 see site\n\nP4", "Other note."]   # v5 cleans links
    assert notes == ["raw/long.md", "raw/other.md"]


def test_other_routes_get_ranked_chunks_unchanged():
    chunks = long_note()
    hits = [(2, 0.9), (4, 0.8)]
    system, passages, _ = assemble_context({"prompt_version": "v5"}, chunks, hits, "opinion")
    assert system == SYSTEM_V1
    assert passages == ["P2\n\nP3 see site", "Other note."]


def test_v9_sends_top_note_whole_for_fact_route_only():
    chunks = long_note()
    hits = [(2, 0.9), (4, 0.8)]
    system, passages, _ = assemble_context({"prompt_version": "v9"}, chunks, hits, "fact")
    assert system == SYSTEM_V1   # whole note, but not the list prompt
    assert passages[0].startswith("P0") and len(passages) == 2
    _, opinion, _ = assemble_context({"prompt_version": "v9"}, chunks, hits, "opinion")
    assert opinion == ["P2\n\nP3 see site", "Other note."]


def test_v10_is_v9_with_its_own_rules():
    chunks = long_note()
    hits = [(2, 0.9), (4, 0.8)]
    for label in ("fact", "opinion", ""):
        v9 = assemble_context({"prompt_version": "v9"}, chunks, hits, label)
        v10 = assemble_context({"prompt_version": "v10"}, chunks, hits, label)
        assert v10[0] == SYSTEM_V10 and v10[1:] == v9[1:]   # same passages, new rules
    assert assemble_context({"prompt_version": "v10"}, chunks, hits, "list")[0] == SYSTEM_LIST


def test_one_quote_per_passage_is_enough():
    # v10's rule 4: later claims from a passage cite it without a quote
    answer = 'You squatted [1] "Squat 100 kg for five reps" and then went home [1].'
    assert check_citations(answer, PASSAGES) == []


def test_v11_is_v10_with_v9s_quote_rule():
    assert "4. With each citation, include a short exact quote from that passage" in SYSTEM_V11
    assert "need only the number" not in SYSTEM_V11
    assert SYSTEM_V11.split("2. ")[0] == SYSTEM_V10.split("2. ")[0]   # same length rule
    chunks, hits = long_note(), [(2, 0.9), (4, 0.8)]
    v9 = assemble_context({"prompt_version": "v9"}, chunks, hits, "fact")
    assert assemble_context({"prompt_version": "v11"}, chunks, hits, "fact") == (SYSTEM_V11, *v9[1:])


def test_v12_differs_from_v9_in_rule_1_only():
    v9, v12 = SYSTEM_V1.splitlines(), SYSTEM_V12.splitlines()
    assert len(v9) == len(v12) and [i for i, (a, b) in enumerate(zip(v9, v12)) if a != b] == [2]   # rule 1's line
    assert v12[2].startswith("1. Fit the length to the question.") and "Never add" not in SYSTEM_V12
    chunks, hits = long_note(), [(2, 0.9), (4, 0.8)]
    v9ctx = assemble_context({"prompt_version": "v9"}, chunks, hits, "fact")
    assert assemble_context({"prompt_version": "v12"}, chunks, hits, "fact") == (SYSTEM_V12, *v9ctx[1:])


def test_v14_adds_multi_note_to_the_length_rule():
    v14 = VARIANTS["v14"]
    assert system_for(v14, "opinion") == system_for(v14, "multi-note") == SYSTEM_V12
    assert system_for(v14, "list") == SYSTEM_LIST
    assert all(system_for(v14, x) == SYSTEM_V1 for x in ("fact", "pick", ""))


def test_v13_uses_the_length_rule_for_opinion_routed_questions_only():
    v13, v9 = VARIANTS["v13"], VARIANTS["v9"]
    assert system_for(v13, "opinion") == SYSTEM_V12
    assert system_for(v13, "list") == SYSTEM_LIST
    for label in ("fact", "pick", "multi-note", ""):
        assert system_for(v13, label) == system_for(v9, label) == SYSTEM_V1
    chunks, hits = long_note(), [(2, 0.9), (4, 0.8)]
    for label in ("fact", "opinion", "list"):
        a, b = (assemble_context({"prompt_version": x}, chunks, hits, label) for x in ("v9", "v13"))
        assert b[1:] == a[1:] and (b[0] == SYSTEM_V12) == (label == "opinion")   # same passages


def test_grouped_citations_are_read():
    # PASSAGES: [1] squat, [2] bench. Before 2026-12-07 a reply citing only [1, 2] failed as "no citations".
    assert check_citations('Squat and bench [1, 2] "Squat 100 kg for five reps" [2] "Bench press 70 kg".', PASSAGES) == []
    assert check_citations("Squat and bench [1, 2].", PASSAGES) == ["[1] has no quote right after it",
                                                                      "[2] has no quote right after it"]
    assert check_citations('Squat [1, 5] "Squat 100 kg for five reps".', PASSAGES) == [
        "cites [5] but only 2 passages exist"]
    # a quote after a group covers the passages that hold it; the others still need their own
    assert check_citations('Both [1, 2] "Squat 100 kg for five reps".', PASSAGES) == ["[2] has no quote right after it"]
    assert check_citations('Both [1, 2] "a deadlift of 140 kg".', PASSAGES) == ["quote after [1, 2] is not in passage 1 or 2"]
    assert check_citations("NOT FOUND [1, 2]", PASSAGES) != []   # a group is a citation, as [1] is
