from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import SecretStr

import clients.reranker_client as rc_mod
from clients.reranker_client import (
    RerankerTransientError,
    clear_cross_encoder_cache,
    is_reranker_active,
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
    monkeypatch.setattr(settings, "RERANKER_ENABLED", True)
    monkeypatch.setattr(settings, "RERANKER_BACKEND", "litellm_rerank")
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

    async def test_disabled_or_none_backend_returns_empty_without_network_call(
        self, mock_arerank: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "RERANKER_ENABLED", False)
        assert is_reranker_active() is False
        resp = await reranker_client(query="q", documents=["d1", "d2"])
        assert resp.results == []
        mock_arerank.assert_not_awaited()

        monkeypatch.setattr(settings, "RERANKER_ENABLED", True)
        monkeypatch.setattr(settings, "RERANKER_BACKEND", "none")
        assert is_reranker_active() is False
        resp2 = await reranker_client(query="q", documents=["d1"])
        assert resp2.results == []
        mock_arerank.assert_not_awaited()

    async def test_tei_http_backend_posts_tei_schema_and_normalizes_scores(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = request.read().decode("utf-8")
            return httpx.Response(
                200,
                json=[
                    {"index": 1, "score": 0.35},
                    {"index": 0, "score": 0.92},
                    {"index": 2, "score": 0.74},
                ],
            )

        transport = httpx.MockTransport(_handler)
        real_async_client = httpx.AsyncClient
        monkeypatch.setattr(
            rc_mod.httpx,
            "AsyncClient",
            lambda **kwargs: real_async_client(transport=transport, **kwargs),
        )
        monkeypatch.setattr(settings, "RERANKER_ENABLED", True)
        monkeypatch.setattr(settings, "RERANKER_BACKEND", "tei_http")
        monkeypatch.setattr(
            settings, "RERANKER_MODEL_PROVIDER_URL", "http://tei.local:8080/rerank"
        )
        monkeypatch.setattr(settings, "RERANKER_MODEL_API_KEY", SecretStr("tei-token"))

        resp = await reranker_client(
            query="revenue", documents=["doc a", "doc b", "doc c"], top_k=2
        )

        assert captured["url"] == "http://tei.local:8080/rerank"
        assert captured["auth"] == "Bearer tei-token"
        assert '"texts"' in captured["body"]
        assert resp.results == [
            {"index": 0, "relevance_score": 0.92},
            {"index": 2, "relevance_score": 0.74},
        ]

    async def test_tei_http_backend_translates_503_to_transient_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        transport = httpx.MockTransport(lambda _req: httpx.Response(503, text="busy"))
        real_async_client = httpx.AsyncClient
        monkeypatch.setattr(
            rc_mod.httpx,
            "AsyncClient",
            lambda **kwargs: real_async_client(transport=transport, **kwargs),
        )
        monkeypatch.setattr(settings, "RERANKER_ENABLED", True)
        monkeypatch.setattr(settings, "RERANKER_BACKEND", "tei_http")
        monkeypatch.setattr(
            settings, "RERANKER_MODEL_PROVIDER_URL", "http://tei.local:8080/rerank"
        )
        monkeypatch.setattr(settings, "RERANKER_MODEL_API_KEY", None)

        with pytest.raises(RerankerTransientError):
            await reranker_client(query="q", documents=["doc 1"])

    async def test_local_cross_encoder_backend_scores_and_sorts_documents(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clear_cross_encoder_cache()
        fake_encoder = MagicMock()
        fake_encoder.predict.return_value = [0.15, 0.88, 0.42]

        monkeypatch.setattr(settings, "RERANKER_ENABLED", True)
        monkeypatch.setattr(settings, "RERANKER_BACKEND", "local_cross_encoder")
        monkeypatch.setattr(
            settings, "RERANKER_MODEL_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        monkeypatch.setattr(rc_mod, "_get_cross_encoder", lambda _name: fake_encoder)

        resp = await reranker_client(
            query="hybrid rag", documents=["low", "best", "mid"], top_k=2
        )

        fake_encoder.predict.assert_called_once_with(
            [("hybrid rag", "low"), ("hybrid rag", "best"), ("hybrid rag", "mid")]
        )
        assert resp.results == [
            {"index": 1, "relevance_score": 0.88},
            {"index": 2, "relevance_score": 0.42},
        ]
