from unittest.mock import MagicMock

import pytest
from openai import AsyncOpenAI, OpenAIError
from pydantic import SecretStr

import clients.embedder_client as embedder_module
from clients.embedder_client import (
    close_embedder_connection,
    create_embedder_client,
    get_embedder_client,
    init_embedder_client,
)
from clients.openai_client import LOCAL_NO_AUTH_API_KEY
from core.settings import settings


# =======================================================
# Fixture-Backed Embedder Client Tests
# =======================================================


@pytest.mark.anyio
class TestMockedEmbedderClient:
    async def test_happy_fixture_replaces_module_embedder(
        self, mock_embedder_model: MagicMock
    ) -> None:
        assert embedder_module.embedder_model is mock_embedder_model
        assert get_embedder_client() is mock_embedder_model

    async def test_happy_default_embedding_creation(
        self, mock_embedder_model: MagicMock
    ) -> None:
        response = await get_embedder_client().embeddings.create(
            model=settings.EMBEDDING_MODEL_NAME,
            input="Hybrid RAG chunk text",
        )

        item = response.data[0]
        assert item.index == 0
        assert item.embedding == [0.1, 0.2, 0.3, 0.4]
        mock_embedder_model.embeddings.create.assert_awaited_once_with(
            model=settings.EMBEDDING_MODEL_NAME,
            input="Hybrid RAG chunk text",
        )

    async def test_happy_batch_embedding_override(
        self, mock_embedder_model: MagicMock
    ) -> None:
        first = MagicMock(index=0, embedding=[1.0, 0.0])
        second = MagicMock(index=1, embedding=[0.0, 1.0])
        batch_response = MagicMock(data=[first, second])
        mock_embedder_model.embeddings.create.return_value = batch_response

        inputs = ["first chunk", "second chunk"]
        response = await get_embedder_client().embeddings.create(
            model=settings.EMBEDDING_MODEL_NAME,
            input=inputs,
        )

        assert [d.embedding for d in response.data] == [[1.0, 0.0], [0.0, 1.0]]
        mock_embedder_model.embeddings.create.assert_awaited_once_with(
            model=settings.EMBEDDING_MODEL_NAME,
            input=inputs,
        )

    async def test_sad_embedding_raises_openai_error(
        self, mock_embedder_model: MagicMock
    ) -> None:
        mock_embedder_model.embeddings.create.side_effect = OpenAIError(
            "Embedding provider unavailable"
        )

        with pytest.raises(OpenAIError, match="Embedding provider unavailable"):
            await get_embedder_client().embeddings.create(
                model=settings.EMBEDDING_MODEL_NAME,
                input="Trigger failure",
            )


# =======================================================
# Embedder Client Initialization & Settings Tests
# =======================================================


@pytest.mark.anyio
class TestEmbedderClientConfig:
    async def test_happy_initializes_with_configured_url_and_secret_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            settings, "EMBEDDING_MODEL_PROVIDER_URL", "https://openrouter.ai/api/v1"
        )
        monkeypatch.setattr(
            settings, "EMBEDDING_MODEL_API_KEY", SecretStr("embed-secret-key")
        )
        monkeypatch.setattr(settings, "EMBEDDING_AUTH_REQUIRED", None)

        try:
            await init_embedder_client()
            client = get_embedder_client()
            assert isinstance(client, AsyncOpenAI)
            assert str(client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
            assert client.api_key == "embed-secret-key"
        finally:
            await close_embedder_connection()
            assert embedder_module.embedder_model is None

    async def test_edge_local_endpoint_uses_sentinel_when_api_key_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(
            settings, "EMBEDDING_MODEL_PROVIDER_URL", "http://localhost:11434/v1"
        )
        monkeypatch.setattr(settings, "EMBEDDING_MODEL_API_KEY", None)
        monkeypatch.setattr(settings, "EMBEDDING_AUTH_REQUIRED", None)

        try:
            await init_embedder_client()
            client = get_embedder_client()
            assert isinstance(client, AsyncOpenAI)
            assert client.api_key == LOCAL_NO_AUTH_API_KEY
        finally:
            await close_embedder_connection()

    async def test_sad_cloud_endpoint_without_api_key_fails_fast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(
            settings, "EMBEDDING_MODEL_PROVIDER_URL", "https://openrouter.ai/api/v1"
        )
        monkeypatch.setattr(settings, "EMBEDDING_MODEL_API_KEY", None)
        monkeypatch.setattr(settings, "EMBEDDING_AUTH_REQUIRED", None)
        monkeypatch.setattr(embedder_module, "embedder_model", None)

        with pytest.raises(ValueError, match="EMBEDDING_MODEL_API_KEY is required"):
            await init_embedder_client()

        assert embedder_module.embedder_model is None

    async def test_edge_does_not_leak_llm_api_key_into_embedder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(settings, "LLM_API_KEY", SecretStr("llm-only-secret"))
        monkeypatch.setattr(
            settings, "EMBEDDING_MODEL_PROVIDER_URL", "http://localhost:11434/v1"
        )
        monkeypatch.setattr(settings, "EMBEDDING_MODEL_API_KEY", None)
        monkeypatch.setattr(settings, "EMBEDDING_AUTH_REQUIRED", None)

        client = create_embedder_client()
        try:
            assert isinstance(client, AsyncOpenAI)
            assert client.api_key == LOCAL_NO_AUTH_API_KEY
        finally:
            await client.close()
