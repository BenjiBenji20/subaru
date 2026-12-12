from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

import clients.reranker_client as rc_mod
from clients.reranker_client import (
    RerankerTransientError,
    reranker_client,
)
from core.settings import settings


class _FakeProviderError(Exception):
    """Generic provider-agnostic error with HTTP status_code (mirrors LiteLLM BaseLLMException)."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(message)


@pytest.fixture
def mock_arerank(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock(
        return_value=SimpleNamespace(results=[{"index": 0, "relevance_score": 0.9}])
    )
    monkeypatch.setattr(rc_mod, "arerank", mock)
    return mock


@pytest.mark.anyio
class TestRerankerClient:
    async def test_happy_forwards_settings_and_timeout(
        self, mock_arerank: AsyncMock
    ) -> None:
        resp = await reranker_client(query="test", documents=["doc 1"], top_k=3)

        assert resp.results == [{"index": 0, "relevance_score": 0.9}]
        mock_arerank.assert_awaited_once()
        kwargs = mock_arerank.await_args.kwargs
        assert kwargs["model"] == settings.RERANKER_MODEL_MODEL_NAME
        assert kwargs["custom_llm_provider"] == settings.RERANKER_PROVIDER
        assert kwargs["api_base"] == settings.RERANKER_MODEL_PROVIDER_URL
        assert kwargs["query"] == "test"
        assert kwargs["documents"] == ["doc 1"]
        assert kwargs["top_n"] == 3
        assert kwargs["return_documents"] is False
        assert kwargs["timeout"] == 30.0

    async def test_omits_api_key_when_unset_or_blank_and_forwards_when_set(
        self, mock_arerank: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "RERANKER_MODEL_API_KEY", None)
        await reranker_client(query="test", documents=["doc 1"])
        assert "api_key" not in mock_arerank.await_args.kwargs

        monkeypatch.setattr(settings, "RERANKER_MODEL_API_KEY", SecretStr("   "))
        await reranker_client(query="test", documents=["doc 1"])
        assert "api_key" not in mock_arerank.await_args.kwargs

        monkeypatch.setattr(settings, "RERANKER_MODEL_API_KEY", SecretStr("rerank-secret"))
        await reranker_client(query="test", documents=["doc 1"])
        assert mock_arerank.await_args.kwargs["api_key"] == "rerank-secret"

    @pytest.mark.parametrize(
        "exc",
        [
            _FakeProviderError(408, "Request Timeout"),
            _FakeProviderError(429, "Rate limit exceeded"),
            _FakeProviderError(500, "Internal Server Error"),
            _FakeProviderError(502, "Bad Gateway"),
            _FakeProviderError(503, "Service Unavailable"),
            _FakeProviderError(504, "Gateway Timeout"),
            _FakeProviderError(400, "litellm.Timeout: Connection timed out."),
            httpx.ReadTimeout("read timed out"),
            httpx.ConnectError("connection refused"),
            httpx.HTTPStatusError(
                "503",
                request=httpx.Request("POST", "https://rerank.test/v1/rerank"),
                response=httpx.Response(503),
            ),
            ConnectionError("reset by peer"),
            TimeoutError("socket timed out"),
        ],
    )
    async def test_translates_transient_errors_to_reranker_transient_error(
        self, mock_arerank: AsyncMock, exc: Exception
    ) -> None:
        mock_arerank.side_effect = exc

        with pytest.raises(RerankerTransientError) as exc_info:
            await reranker_client(query="q", documents=["d"])

        assert exc_info.value.__cause__ is exc

    @pytest.mark.parametrize(
        "exc",
        [
            _FakeProviderError(400, "Bad Request: invalid model"),
            _FakeProviderError(401, "Invalid API key"),
            _FakeProviderError(403, "Forbidden"),
            _FakeProviderError(404, "Endpoint not found"),
            ValueError("Unsupported provider"),
        ],
    )
    async def test_reraises_permanent_errors_without_wrapping(
        self, mock_arerank: AsyncMock, exc: Exception
    ) -> None:
        mock_arerank.side_effect = exc

        with pytest.raises(type(exc)) as exc_info:
            await reranker_client(query="q", documents=["d"])

        assert not isinstance(exc_info.value, RerankerTransientError)
        assert exc_info.value is exc
