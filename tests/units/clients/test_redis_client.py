from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr

import clients.redis_client as redis_module
from core.settings import settings


@pytest.mark.anyio
class TestRedisClientLifecycleAndConfig:
    async def test_happy_uses_test_redis_url_in_test_env_and_omits_tls_for_plain_redis(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded_pool_kwargs: list[dict] = []
        fake_pool = MagicMock()
        fake_client = MagicMock()
        fake_client.ping = AsyncMock(return_value=True)
        fake_client.aclose = AsyncMock(return_value=None)

        def _fake_from_url(**kwargs):
            recorded_pool_kwargs.append(kwargs)
            return fake_pool

        monkeypatch.setattr(redis_module, "_redis_client", None)
        monkeypatch.setattr(redis_module.ConnectionPool, "from_url", _fake_from_url)
        monkeypatch.setattr(redis_module.AsyncRedis, "from_pool", lambda _p: fake_client)
        monkeypatch.setattr(settings, "ENVIRONMENT", "test")
        monkeypatch.setattr(settings, "REDIS_URL", "redis://dev-redis:6379/0")
        monkeypatch.setattr(settings, "TEST_REDIS_URL", "redis://test-redis:6379/1")
        monkeypatch.setattr(settings, "REDIS_KEY", SecretStr("   "))
        monkeypatch.setattr(settings, "REDIS_SSL_CERT_REQS", "none")

        await redis_module.init_redis_client()

        assert redis_module.redis_client() is fake_client
        fake_client.ping.assert_awaited_once()
        assert len(recorded_pool_kwargs) == 1
        assert recorded_pool_kwargs[0]["url"] == "redis://test-redis:6379/1"
        assert recorded_pool_kwargs[0]["password"] is None
        assert "ssl_cert_reqs" not in recorded_pool_kwargs[0]

        await redis_module.close_redis_connection()
        fake_client.aclose.assert_awaited_once()
        assert redis_module.redis_client() is None

    async def test_happy_forwards_ssl_cert_reqs_and_password_for_rediss(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded_pool_kwargs: list[dict] = []
        fake_client = MagicMock()
        fake_client.ping = AsyncMock(return_value=True)
        fake_client.aclose = AsyncMock(return_value=None)

        monkeypatch.setattr(redis_module, "_redis_client", None)
        monkeypatch.setattr(
            redis_module.ConnectionPool,
            "from_url",
            lambda **kw: (recorded_pool_kwargs.append(kw) or MagicMock()),
        )
        monkeypatch.setattr(redis_module.AsyncRedis, "from_pool", lambda _p: fake_client)
        monkeypatch.setattr(settings, "ENVIRONMENT", "prod")
        monkeypatch.setattr(settings, "REDIS_URL", "rediss://upstash.example:6379/0")
        monkeypatch.setattr(settings, "REDIS_KEY", SecretStr("upstash-pass"))
        monkeypatch.setattr(settings, "REDIS_SSL_CERT_REQS", "required")

        await redis_module.init_redis_client()

        assert recorded_pool_kwargs[0]["url"] == "rediss://upstash.example:6379/0"
        assert recorded_pool_kwargs[0]["password"] == "upstash-pass"
        assert recorded_pool_kwargs[0]["ssl_cert_reqs"] == "required"

        await redis_module.close_redis_connection()

    async def test_sad_missing_redis_url_raises_value_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(redis_module, "_redis_client", None)
        monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
        monkeypatch.setattr(settings, "REDIS_URL", None)
        monkeypatch.setattr(settings, "TEST_REDIS_URL", None)

        with pytest.raises(ValueError, match="REDIS_URL is not configured"):
            await redis_module.init_redis_client()

    async def test_sad_ping_failure_closes_client_and_reraises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.ping = AsyncMock(side_effect=ConnectionError("Redis offline"))
        fake_client.aclose = AsyncMock(return_value=None)

        monkeypatch.setattr(redis_module, "_redis_client", None)
        monkeypatch.setattr(
            redis_module.ConnectionPool, "from_url", lambda **kw: MagicMock()
        )
        monkeypatch.setattr(redis_module.AsyncRedis, "from_pool", lambda _p: fake_client)
        monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
        monkeypatch.setattr(settings, "REDIS_URL", "redis://localhost:6379/0")

        with pytest.raises(ConnectionError, match="Redis offline"):
            await redis_module.init_redis_client()

        fake_client.aclose.assert_awaited_once()
        assert redis_module.redis_client() is None
