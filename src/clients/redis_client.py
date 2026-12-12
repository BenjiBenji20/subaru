from typing import Any

from redis.asyncio import ConnectionPool, Redis as AsyncRedis

from core.settings import settings

_redis_client: AsyncRedis | None = None


async def init_redis_client() -> None:
    """Initialize and verify the singleton AsyncRedis client (multi-env & TLS aware)."""
    global _redis_client

    redis_url = settings.active_redis_url
    if not redis_url:
        raise ValueError("REDIS_URL is not configured.")

    if _redis_client is not None:
        await close_redis_connection()

    password = settings.get_secret(settings.REDIS_KEY)

    pool_kwargs: dict[str, Any] = {
        "url": redis_url,
        "password": password,
        "max_connections": 20,
        "decode_responses": True,
        "socket_timeout": 5.0,
        "socket_connect_timeout": 5.0,
    }
    if redis_url.lower().startswith("rediss://") and settings.REDIS_SSL_CERT_REQS is not None:
        pool_kwargs["ssl_cert_reqs"] = settings.REDIS_SSL_CERT_REQS

    pool = ConnectionPool.from_url(**pool_kwargs)
    _redis_client = AsyncRedis.from_pool(pool)

    try:
        await _redis_client.ping()
    except Exception:
        await close_redis_connection()
        raise


async def close_redis_connection() -> None:
    """Close the singleton AsyncRedis client and clear the reference."""
    global _redis_client
    client = _redis_client
    _redis_client = None
    if client is not None:
        await client.aclose()


def redis_client() -> AsyncRedis | None:
    """Return the active singleton AsyncRedis client."""
    return _redis_client
