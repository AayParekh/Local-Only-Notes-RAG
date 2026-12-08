"""Shared fixtures. Every test runs on made-up notes and fake models.

KB:PRIVACY tests never call load_config or read data_dir: no real note text, no Ollama, no model download.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import pytest

from journal_rag.core import search


class FakeTokenizer:
    """Whitespace 'tokenizer' with the two calls chunk.shrink makes on a Hugging Face tokenizer."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, ids):
        return " ".join(ids)


def n_words(text):
    return len(text.split())


@pytest.fixture
def tok():
    return FakeTokenizer()


@pytest.fixture(autouse=True)
def clear_search_caches():
    # KB:GOTCHA search caches are keyed by id(chunks); a new DataFrame in the next test can reuse a freed id.
    search._bm25_cache.clear()
    search._rare_cache.clear()
    yield
    search._bm25_cache.clear()
    search._rare_cache.clear()


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def corpus():
    """Five chunks from four notes, with hand-set 4-d vectors. Row order is the chunk index."""
    rows = [
        ("raw/gym.md#0", "raw/gym.md", "Gym log", "personal", "Squat 100 kg for five reps.", [1, 0, 0, 0]),
        ("raw/gym.md#1", "raw/gym.md", "Gym log", "personal", "Bench press 70 kg.", [0.9, 0.1, 0, 0]),
        ("raw/food.md#0", "raw/food.md", "Recipes", "personal", "Pasta with garlic and olive oil.", [0, 1, 0, 0]),
        ("raw/book.md#0", "raw/book.md", "Book highlights", "quotes", "Squats build strength, said the author.",
         [0.8, 0, 0.2, 0]),
        ("raw/trip.md#0", "raw/trip.md", "Trip", "personal", "Visited Oaxaca markets and ate mole.", [0, 0, 1, 0]),
    ]
    chunks = pd.DataFrame(rows, columns=["chunk_id", "note_id", "title", "kind", "text", "vec"])
    chunks["embed_text"] = chunks["title"] + "\n" + chunks["text"]
    chunks["n_tokens"] = chunks["embed_text"].map(n_words)
    vecs = np.stack([_unit(v) for v in chunks.pop("vec")])
    return chunks, vecs


@pytest.fixture
def cfg():
    return {"search_method": "dense", "k_candidates": 50, "bm25_stem": True, "rrf_k": 60,
            "embed_model": "fake", "rare_boost": 0, "rare_max_df": 0.25, "rerank_on": False}


@pytest.fixture
def fake_query(monkeypatch):
    """Make search.search embed every question as the given vector."""
    def set_vector(v):
        monkeypatch.setattr(search, "embed_query", lambda model, q, name: _unit(v))
    return set_vector
