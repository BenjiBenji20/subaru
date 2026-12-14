import json

from loguru import logger
from redis.asyncio import Redis as AsyncRedis

from modules.mcp_server.turn_memory.schema import TurnDetail


def _turn_redis_key(thread_id: str, turn_id: str) -> str:
    return f"thread:{thread_id}:turn:{turn_id}"


class TurnMemoryRepository:
    """Async Redis turn memory access layer."""

    def __init__(
        self,
        redis: AsyncRedis | None = None,
    ):
        self._redis = redis

    async def get_turns_from_redis(
        self,
        thread_id: str,
        turn_ids: list[str],
    ) -> dict[str, TurnDetail]:
        """Batch-fetch thread-scoped previous turns from Async Redis."""
        if not turn_ids:
            return {}
        if self._redis is None:
            raise RuntimeError("Redis client was not provided to TurnMemoryRepository.")

        keys = [_turn_redis_key(thread_id, tid) for tid in turn_ids]
        raw_values = await self._redis.mget(keys)

        found: dict[str, TurnDetail] = {}
        for tid, raw in zip(turn_ids, raw_values):
            if raw is None:
                continue
            try:
                data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
                if isinstance(data, dict):
                    data.setdefault("turn_id", tid)
                    found[tid] = TurnDetail.model_validate(data)
            except Exception as exc:
                logger.warning(
                    "Skipping malformed Redis turn payload for thread='%s', turn='%s' (%s: %s).",
                    thread_id,
                    tid,
                    type(exc).__name__,
                    exc,
                )
        return found
