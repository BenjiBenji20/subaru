from redis.asyncio import Redis as AsyncRedis, ConnectionPool
from core.settings import settings

_redis_client: AsyncRedis | None = None


async def init_redis_client() -> None:
    global _redis_client

    if not settings.REDIS_URL:
        raise ValueError("REDIS_URL is not configured.")

    if _redis_client is not None:
        await close_redis_connection()

    password = settings.get_secret(settings.REDIS_KEY)

    pool = ConnectionPool.from_url(
        url=settings.REDIS_URL,
        password=password,
        max_connections=20,
        decode_responses=True,
        socket_timeout=5.0,
        socket_connect_timeout=5.0,
    )

    _redis_client = AsyncRedis.from_pool(pool)

    try:
        await _redis_client.ping()
    except Exception:
        await close_redis_connection()
        raise


async def close_redis_connection() -> None:
    global _redis_client
    client = _redis_client
    _redis_client = None
    if client:
        await client.aclose()


def redis_client() -> AsyncRedis | None:
    return _redis_client
