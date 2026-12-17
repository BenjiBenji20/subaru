import json
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from modules.mcp_server.resources.turn_memory.repository import _turn_redis_key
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


@pytest.mark.asyncio
async def test_memory_read_helpers_and_batch_turn_caching() -> None:
    conv_id = uuid4()
    t1 = str(uuid4())
    t2 = str(uuid4())

    pipe = MagicMock()
    pipe.set = MagicMock()
    pipe.execute = AsyncMock(return_value=[True, True])
    pipe.__aenter__ = AsyncMock(return_value=pipe)
    pipe.__aexit__ = AsyncMock(return_value=None)

    redis_mock = MagicMock()
    redis_mock.get = AsyncMock(
        side_effect=[
            json.dumps({"id": str(uuid4()), "title": "Memory"}),
            None,
            "{bad-json",
            json.dumps([{"turn_id": t1, "summary": "S1"}]),
            None,
            json.dumps({"not": "a-list"}),
        ]
    )
    redis_mock.pipeline = MagicMock(return_value=pipe)

    utils = MaintainCacheKeyUtils(async_cache=redis_mock)

    focus_hit = await utils.get_memory_focus_topic(conv_id)
    assert focus_hit is not None and focus_hit["title"] == "Memory"
    assert await utils.get_memory_focus_topic(conv_id) is None
    assert await utils.get_memory_focus_topic(conv_id) is None

    recent_hit = await utils.get_memory_recent_turns(conv_id)
    assert recent_hit == [{"turn_id": t1, "summary": "S1"}]
    assert await utils.get_memory_recent_turns(conv_id) is None
    assert await utils.get_memory_recent_turns(conv_id) is None

    await utils.cache_memory_turn_details(
        conv_id,
        [
            {"turn_id": t1, "summary": "S1"},
            {"turn_id": t2, "summary": "S2"},
            {"summary": "missing-id-skipped"},
        ],
    )
    assert pipe.set.call_count == 2
    for call in pipe.set.call_args_list:
        assert call.kwargs["ex"] == MEMORY_HOT_CACHE_TTL_SEC


@pytest.mark.asyncio
async def test_direct_instantiation_unwraps_fastapi_depends_and_uses_redis_singleton(
    mock_redis_client,
) -> None:
    """Direct MaintainCacheKeyUtils() outside FastAPI DI must resolve redis_client(), not Depends."""
    conv_id = uuid4()
    utils = MaintainCacheKeyUtils()

    assert utils.async_cache is mock_redis_client
    acquired = await utils.acquire_memory_write_lock(conv_id, "tok-direct")
    assert acquired is True
    mock_redis_client.set.assert_awaited_once_with(
        name=f"memory:lock:{conv_id}",
        value="tok-direct",
        nx=True,
        ex=MEMORY_WRITE_LOCK_TTL_SEC,
    )
