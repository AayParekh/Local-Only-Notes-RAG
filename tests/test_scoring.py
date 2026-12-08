"""Answer matching rules, evaluation metrics and the judge's code rule."""
from math import isclose

import pandas as pd
import pytest

from journal_rag.evals.compare import paired_bootstrap
from journal_rag.evals.evaluate import rank_metrics, within_budget
from journal_rag.evals.judge import declined
from journal_rag.evals.pass_at_k import pass_rates
from journal_rag.evals.scoring import answer_ok, split_phrases
from journal_rag.evals.textnorm import norm, phrase_in

# --- phrase matching ----------------------------------------------------------------------------------------------

def test_phrase_matches_at_word_start():
    assert phrase_in("Jan", "back in January")
    assert not phrase_in("anuary", "back in January")


def test_short_items_need_whole_words():
    assert phrase_in("LA", "moved to LA in May")
    assert not phrase_in("LA", "lake house")
    assert not phrase_in("No", "I know")


def test_numbers_reject_neighbouring_decimals_and_ignore_separators():
    assert phrase_in("20", "about 20 reps")
    assert not phrase_in("20", "weighed 20.5 kg")
    assert not phrase_in("200", "1,200 steps")
    assert phrase_in("1,000", "spent 1000 dollars")


def test_quotes_and_punctuation_between_words():
    assert phrase_in("don't stop", "I don’t   stop")
    assert phrase_in("olive oil", "olive-oil")


def test_norm_drops_punctuation_and_case():
    assert norm("Raw/My Note.md") == norm("raw my note md")


def test_answer_ok():
    assert answer_ok("NOT FOUND", "unanswerable", []) is True
    assert answer_ok("It is 100 kg [1]", "unanswerable", []) is False
    assert answer_ok("100 kg for 5 reps", "fact", ["100 kg", "5"]) is True
    assert answer_ok("100 kg", "fact", ["100 kg", "5"]) is False
    assert answer_ok("100 kg. NOT FOUND for reps", "fact", ["100 kg"]) is False
    assert answer_ok("anything", "opinion", []) is None   # judge-only question


def test_split_phrases():
    assert split_phrases("a | b||c ") == ["a ", " b", "c "]


# --- retrieval metrics --------------------------------------------------------------------------------------------

def test_rank_metrics_any_and_all():
    ranked = ["x", "b", "y", "z", "w", "a"]
    any_ = rank_metrics("any", ["a", "b"], ranked)
    assert any_["recall5"] == 1.0 and isclose(any_["mrr"], 0.5) and any_["gold_ranks"] == "6;2"
    all_ = rank_metrics("all", ["a", "b"], ranked)
    assert all_["recall5"] == 0.5 and all_["recall20"] == 1.0
    miss = rank_metrics("any", ["q"], ranked)
    assert miss["recall5"] == 0.0 and miss["mrr"] == 0.0 and miss["gold_ranks"] == "-"


def test_within_budget_always_sends_one_chunk():
    n_tok = {0: 500, 1: 100, 2: 100}
    assert within_budget([(0, 1.0), (1, 0.9)], n_tok, 200) == [0]
    assert within_budget([(1, 1.0), (2, 0.9), (0, 0.8)], n_tok, 250) == [1, 2]


# --- significance and consistency ---------------------------------------------------------------------------------

def test_paired_bootstrap_tie_and_clear_win():
    a = pd.Series([1, 0, 1, 1, 0, 1], index=list("abcdef"), dtype=float)
    assert paired_bootstrap(a, a) == (0.0, 0.0, 0.0)
    better = pd.Series([1.0] * 40, index=range(40))
    worse = pd.Series([1.0] * 10 + [0.0] * 30, index=range(40))
    mean, lo, hi = paired_bootstrap(better, worse)
    assert isclose(mean, 0.75) and lo > 0
    assert paired_bootstrap(a, pd.Series([1.0], index=["a"])) is None


def test_paired_bootstrap_is_deterministic():
    x = pd.Series([1, 0, 1, 0, 1, 1, 0, 1], dtype=float)
    y = pd.Series([0, 0, 1, 1, 1, 0, 0, 1], dtype=float)
    assert paired_bootstrap(x, y) == paired_bootstrap(x, y)


def test_pass_at_k_and_pass_hat_k():
    rates = pass_rates(pd.Series({"always": 5, "never": 0, "once": 1}), 5)
    at1, hat1 = rates[1]
    assert at1.tolist() == pytest.approx([1.0, 0.0, 0.2])
    assert hat1.tolist() == pytest.approx([1.0, 0.0, 0.2])
    at5, hat5 = rates[5]
    assert at5.tolist() == [1.0, 0.0, 1.0]
    assert hat5.tolist() == [1.0, 0.0, 0.0]


def test_judge_declined_rule():
    assert declined("NOT FOUND")
    assert declined("not found in the notes")
    assert not declined("100 kg [1] \"Squat 100 kg\". NOT FOUND for the rest.")
