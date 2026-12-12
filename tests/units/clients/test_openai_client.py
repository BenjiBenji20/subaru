from unittest.mock import MagicMock

import pytest
from openai import AsyncOpenAI, OpenAIError
from pydantic import SecretStr

import clients.openai_client as openai_module
from clients.openai_client import (
    LOCAL_NO_AUTH_API_KEY,
    close_model_connection,
    create_llm_client,
    create_vlm_client,
    get_llm_client,
    get_vlm_client,
    init_model_clients,
    is_known_cloud_endpoint,
)
from core.settings import settings


# =======================================================
# Fixture-Backed OpenAI Client Tests
# =======================================================


@pytest.mark.anyio
class TestMockedOpenAIClient:
    async def test_happy_fixture_replaces_module_client(self, mock_model_client: MagicMock) -> None:
        assert openai_module.model_client is mock_model_client
        assert get_llm_client() is mock_model_client
        assert get_vlm_client() is mock_model_client

    async def test_happy_default_text_completion(self, mock_model_client: MagicMock) -> None:
        messages = [{"role": "user", "content": "Hello"}]

        response = await get_llm_client().chat.completions.create(
            model=settings.VLM_MODEL_NAME,
            messages=messages,
        )

        message = response.choices[0].message
        assert message.content == "Send a greeting."
        assert message.tool_calls is None
        mock_model_client.chat.completions.create.assert_awaited_once_with(
            model=settings.VLM_MODEL_NAME,
            messages=messages,
        )

    async def test_sad_completion_raises_openai_error(self, mock_model_client: MagicMock) -> None:
        mock_model_client.chat.completions.create.side_effect = OpenAIError("Provider unavailable")

        with pytest.raises(OpenAIError, match="Provider unavailable"):
            await get_llm_client().chat.completions.create(
                model=settings.VLM_MODEL_NAME,
                messages=[{"role": "user", "content": "Trigger failure"}],
            )


# =======================================================
# Client Initialization, Auth & VLM Separation Tests
# =======================================================


@pytest.mark.anyio
class TestOpenAIClientConfig:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://openrouter.ai/api/v1", True),
            ("https://api.openai.com/v1", True),
            ("https://my-org.openai.azure.com/openai/v1", True),
            ("http://localhost:11434/v1", False),
            ("http://host.docker.internal:11434/v1", False),
            ("http://ollama:11434/v1", False),
            ("http://192.168.1.50:8000/v1", False),
            ("https://llm.internal.corp/v1", False),
        ],
    )
    def test_cloud_endpoint_detection(self, url: str, expected: bool) -> None:
        assert is_known_cloud_endpoint(url) is expected

    async def test_happy_initializes_with_configured_url_and_secret_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", SecretStr("test-secret-key"))
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", None)
        monkeypatch.setattr(settings, "VLM_PROVIDER_URL", None)
        monkeypatch.setattr(settings, "VLM_API_KEY", None)
        monkeypatch.setattr(settings, "VLM_AUTH_REQUIRED", None)

        try:
            await init_model_clients()
            llm = get_llm_client()
            vlm = get_vlm_client()
            assert isinstance(llm, AsyncOpenAI)
            assert vlm is llm
            assert str(llm.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
            assert llm.api_key == "test-secret-key"
        finally:
            await close_model_connection()

    async def test_edge_local_endpoint_uses_sentinel_when_api_key_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "http://localhost:11434/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", None)
        monkeypatch.setattr(settings, "VLM_PROVIDER_URL", None)
        monkeypatch.setattr(settings, "VLM_API_KEY", None)
        monkeypatch.setattr(settings, "VLM_AUTH_REQUIRED", None)

        try:
            await init_model_clients()
            llm = get_llm_client()
            assert isinstance(llm, AsyncOpenAI)
            assert str(llm.base_url).rstrip("/") == "http://localhost:11434/v1"
            assert llm.api_key == LOCAL_NO_AUTH_API_KEY
        finally:
            await close_model_connection()

    async def test_sad_cloud_endpoint_without_api_key_fails_fast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", None)
        monkeypatch.setattr(openai_module, "model_client", None)
        monkeypatch.setattr(openai_module, "vlm_client", None)

        with pytest.raises(ValueError, match="LLM_API_KEY is required"):
            await init_model_clients()

        assert openai_module.model_client is None
        assert openai_module.vlm_client is None

    async def test_explicit_auth_required_overrides_url_detection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "http://localhost:11434/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", True)
        with pytest.raises(ValueError, match="LLM_API_KEY is required"):
            create_llm_client()

        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", False)
        client = create_llm_client()
        try:
            assert client.api_key == LOCAL_NO_AUTH_API_KEY
        finally:
            await client.close()

    async def test_mixed_cloud_llm_and_local_vlm_creates_separate_clients_without_leaking_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", SecretStr("cloud-llm-key"))
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", None)
        monkeypatch.setattr(settings, "VLM_PROVIDER_URL", "http://host.docker.internal:11434/v1")
        monkeypatch.setattr(settings, "VLM_API_KEY", None)
        monkeypatch.setattr(settings, "VLM_AUTH_REQUIRED", None)

        try:
            await init_model_clients()
            llm = get_llm_client()
            vlm = get_vlm_client()
            assert vlm is not llm
            assert str(llm.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
            assert llm.api_key == "cloud-llm-key"
            assert str(vlm.base_url).rstrip("/") == "http://host.docker.internal:11434/v1"
            assert vlm.api_key == LOCAL_NO_AUTH_API_KEY
        finally:
            await close_model_connection()
            assert openai_module.model_client is None
            assert openai_module.vlm_client is None

    async def test_sad_distinct_cloud_vlm_missing_key_closes_llm_and_fails_fast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "http://localhost:11434/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", None)
        monkeypatch.setattr(settings, "VLM_PROVIDER_URL", "https://api.openai.com/v1")
        monkeypatch.setattr(settings, "VLM_API_KEY", None)
        monkeypatch.setattr(settings, "VLM_AUTH_REQUIRED", None)

        with pytest.raises(ValueError, match="VLM_API_KEY is required"):
            await init_model_clients()

        assert openai_module.model_client is None
        assert openai_module.vlm_client is None

    async def test_create_vlm_client_uses_dedicated_vlm_key_when_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", SecretStr("llm-key"))
        monkeypatch.setattr(settings, "VLM_PROVIDER_URL", "https://api.openai.com/v1")
        monkeypatch.setattr(settings, "VLM_API_KEY", SecretStr("vlm-key"))
        monkeypatch.setattr(settings, "VLM_AUTH_REQUIRED", None)

        client = create_vlm_client()
        try:
            assert str(client.base_url).rstrip("/") == "https://api.openai.com/v1"
            assert client.api_key == "vlm-key"
        finally:
            await client.close()
