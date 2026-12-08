"""cite_counts.py: each reply's citation pattern, counted per router label (made-up replies)."""
import pandas as pd

from journal_rag.evals.cite_counts import declines, kind, table


def test_kinds():
    assert kind("NOT FOUND") == "not_found"
    assert kind("You squat 100 kg.") == "no_cite"
    assert kind("It was fine [4, 2].") == "grouped_only"
    assert kind("It was fine [4]. Then home [2].") == "no_quote"
    assert kind('It was fine [4] "it was fine overall". Then home [2].') == "some_quoted"
    assert kind('Fine [4] “it was fine overall”. Home [4].') == "all_quoted"   # curly quotes; one quote per passage
    assert kind('Fine [4, 2] "it was fine overall". Home [4].') == "all_quoted"   # a quote after a group


def test_table_counts_per_route():
    answers = pd.DataFrame({"answer": ["NOT FOUND", "x [1]", 'y [1] "a quote here ok"', "z [1, 2]"],
                            "citations_ok": ["True", "False", "True", "False"],
                            "route": ["fact", "fact", "opinion", "opinion"]})
    t = table(answers)
    assert t.loc["fact", ["n", "ok", "not_found", "no_quote"]].tolist() == [2, 1, 1, 1]
    assert t.loc["opinion", ["grouped", "grouped_only", "all_quoted"]].tolist() == [1, 1, 1]
    assert t.loc["all", "n"] == 4 and t.loc["all", "nf_cited"] == 0
    t = table(pd.DataFrame({"answer": ['It was the red one [1] "the red one". NOT FOUND'], "citations_ok": ["True"],
                            "route": ["fact"]}))
    assert t.loc["fact", "nf_cited"] == 1


def test_declines_in_other_words():
    assert declines("NOT FOUND") and declines("The passages don't say which one [2].")
    assert declines("The notes do not mention it.") and declines("the passage does not state a time")
    assert not declines("She said the notes were great [1].") and not declines("I don't say it")
