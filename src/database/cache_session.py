from typing import AsyncGenerator
import redis.asyncio as aioredis
from clients.redis_client import redis_client


async def get_async_cache() -> AsyncGenerator[aioredis.Redis, None]:
    """FastAPI dependency for accessing the singleton async Redis cache instance."""
    client = redis_client()
    if client is None:
        raise RuntimeError(
            "Redis client is not initialized. Call init_redis_client() first."
        )
    yield client
