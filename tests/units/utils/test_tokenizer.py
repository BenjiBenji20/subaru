import os

import pytest
import tiktoken

from core.settings import settings
import utils.tokenizer as tok_mod
from utils.tokenizer import (
    FallbackTokenizer,
    clear_tokenizer_cache,
    count_tokens,
    get_tokenizer,
)


@pytest.fixture(autouse=True)
def _reset_cache():
    clear_tokenizer_cache()
    yield
    clear_tokenizer_cache()


def test_get_tokenizer_loads_and_caches_tiktoken_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "TOKENIZER_ENCODING", "cl100k_base")
    monkeypatch.setattr(settings, "TIKTOKEN_CACHE_DIR", None)

    tok1 = get_tokenizer()
    tok2 = get_tokenizer()

    assert isinstance(tok1, tiktoken.Encoding)
    assert tok1 is tok2
    assert tok1.name == "cl100k_base"
    assert count_tokens("Hello hybrid RAG world!") > 0
    assert count_tokens("") == 0


def test_get_tokenizer_sets_tiktoken_cache_dir_env_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.setattr(settings, "TIKTOKEN_CACHE_DIR", "/tmp/tiktoken-cache")
    monkeypatch.setattr(tok_mod.tiktoken, "get_encoding", lambda name: FallbackTokenizer(name))

    tok = get_tokenizer("cl100k_base")
    assert os.environ.get("TIKTOKEN_CACHE_DIR") == "/tmp/tiktoken-cache"
    assert tok.name == "fallback:cl100k_base"


def test_get_tokenizer_falls_back_gracefully_when_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _offline_error(_name: str):
        raise ConnectionError("Air-gapped environment: cannot reach openaipublic")

    monkeypatch.setattr(tok_mod.tiktoken, "get_encoding", _offline_error)
    monkeypatch.setattr(settings, "TOKENIZER_ENCODING", "cl100k_base")

    tok = get_tokenizer()
    assert isinstance(tok, FallbackTokenizer)
    assert tok.name == "fallback:cl100k_base"
    tokens = tok.encode("Hybrid agentic retrieval system with comprehensive documentation.")
    assert len(tokens) >= 6
    assert count_tokens("short text") >= 2
    assert tok.encode("") == []
