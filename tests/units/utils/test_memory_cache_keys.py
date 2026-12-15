import json
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from modules.mcp_server.turn_memory.repository import _turn_redis_key
from utils.maintain_cache_key import (
    MEMORY_HOT_CACHE_TTL_SEC,
    MEMORY_WRITE_LOCK_TTL_SEC,
    MaintainCacheKeyUtils,
)


def test_memory_key_patterns_match_mcp_turn_memory_contract() -> None:
    conv_id = uuid4()
    turn_id = uuid4()

    assert MaintainCacheKeyUtils.get_memory_focus_topic_key(conv_id) == f"memory:focus:{conv_id}"
    assert MaintainCacheKeyUtils.get_memory_recent_turns_key(conv_id) == f"memory:recent:{conv_id}"
    assert MaintainCacheKeyUtils.get_memory_write_lock_key(conv_id) == f"memory:lock:{conv_id}"
    assert (
        MaintainCacheKeyUtils.get_memory_turn_key(conv_id, turn_id)
        == _turn_redis_key(str(conv_id), str(turn_id))
    )


@pytest.mark.asyncio
async def test_memory_lock_and_pipeline_caching() -> None:
    conv_id = uuid4()
    turn_id = str(uuid4())

    pipe = MagicMock()
    pipe.set = MagicMock()
    pipe.execute = AsyncMock(return_value=[True, True, True])
    pipe.__aenter__ = AsyncMock(return_value=pipe)
    pipe.__aexit__ = AsyncMock(return_value=None)

    redis_mock = MagicMock()
    redis_mock.set = AsyncMock(return_value=True)
    redis_mock.eval = AsyncMock(return_value=1)
    redis_mock.delete = AsyncMock(return_value=2)
    redis_mock.pipeline = MagicMock(return_value=pipe)

    utils = MaintainCacheKeyUtils(async_cache=redis_mock)

    assert await utils.acquire_memory_write_lock(conv_id, "tok-1") is True
    redis_mock.set.assert_awaited_once_with(
        name=f"memory:lock:{conv_id}",
        value="tok-1",
        nx=True,
        ex=MEMORY_WRITE_LOCK_TTL_SEC,
    )

    assert await utils.release_memory_write_lock(conv_id, "tok-1") is True
    redis_mock.eval.assert_awaited_once()

    await utils.cache_memory_hot_state(
        conversation_id=conv_id,
        focus_topic_payload={"id": str(uuid4()), "title": "Memory"},
        recent_turns_payload=[{"turn_id": turn_id, "summary": "Short summary"}],
        turn_payload={"turn_id": turn_id, "summary": "Short summary"},
    )
    assert pipe.set.call_count == 3
    for call in pipe.set.call_args_list:
        assert call.kwargs["ex"] == MEMORY_HOT_CACHE_TTL_SEC
        json.loads(call.kwargs["value"])

    await utils.invalidate_conversation_memory_cache(conv_id, include_turns=False)
    redis_mock.delete.assert_awaited_once_with(
        f"memory:focus:{conv_id}",
        f"memory:recent:{conv_id}",
    )
