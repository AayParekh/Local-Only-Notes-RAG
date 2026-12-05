"""The local-only model guard and config overrides."""
from types import SimpleNamespace

import pytest

from journal_rag.config import apply_overrides
from journal_rag.suggest_questions import ensure_local


class FakeOllama:
    def __init__(self, installed, remote_host=None):
        self.installed, self.remote_host = installed, remote_host

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=m) for m in self.installed])

    def show(self, name):
        return SimpleNamespace(remote_host=self.remote_host)


def test_local_installed_model_is_allowed():
    ensure_local(FakeOllama(["gemma4:e4b"]), "gemma4:e4b")
    ensure_local(FakeOllama(["mistral:latest"]), "mistral")


@pytest.mark.parametrize("client, name", [
    (FakeOllama(["gpt-oss:120b-cloud"]), "gpt-oss:120b-cloud"),     # cloud-tagged
    (FakeOllama(["gemma4:e4b"]), "qwen3.5:9b"),                      # not installed
    (FakeOllama(["gemma4:e4b"], remote_host="https://x.example"), "gemma4:e4b"),   # served remotely
])
def test_non_local_models_are_refused(client, name):
    with pytest.raises(SystemExit):
        ensure_local(client, name)


def test_overrides_are_typed_like_yaml():
    cfg = {"chunk_tokens": 150, "rerank_on": False, "search_method": "dense"}
    apply_overrides(cfg, ["chunk_tokens=250", "rerank_on=true", "search_method=hybrid"])
    assert cfg == {"chunk_tokens": 250, "rerank_on": True, "search_method": "hybrid"}


@pytest.mark.parametrize("pair", ["unknown_key=1", "chunk_tokens"])
def test_bad_overrides_exit(pair):
    with pytest.raises(SystemExit):
        apply_overrides({"chunk_tokens": 150}, [pair])
