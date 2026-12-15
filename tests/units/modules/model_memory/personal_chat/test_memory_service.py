from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.repository import OptimisticLockError
from modules.model_memory.personal_chat.schema import (
    ConversationMemoryPort,
    MemoryReadContext,
    MemoryReadRequest,
    MemoryWriteRequest,
    MemoryWriteResult,
)
from modules.model_memory.personal_chat.service import PersonalMemoryService
from shares.route_enums import PipelineRoute


def _make_session_factory():
    sessions: list[SimpleNamespace] = []

    @asynccontextmanager
    async def _factory():
        session = SimpleNamespace(
            commit=AsyncMock(),
            rollback=AsyncMock(),
            close=AsyncMock(),
            closed=False,
        )
        sessions.append(session)
        try:
            yield session
        finally:
            session.closed = True

    return _factory, sessions


def _make_cache_mock(*, lock_results=None):
    return SimpleNamespace(
        acquire_memory_write_lock=AsyncMock(
            side_effect=lock_results if lock_results is not None else [True]
        ),
        release_memory_write_lock=AsyncMock(return_value=True),
        invalidate_conversation_memory_cache=AsyncMock(),
        cache_memory_hot_state=AsyncMock(),
    )


def _make_vector_store_mock():
    return SimpleNamespace(
        set_turns_branch_active=AsyncMock(return_value=1),
        upsert_topic=AsyncMock(),
        upsert_turns=AsyncMock(),
    )


def test_personal_memory_service_conforms_to_conversation_memory_port() -> None:
    factory, _ = _make_session_factory()
    service = PersonalMemoryService(
        session_factory=factory,
        cache_utils=_make_cache_mock(),
        vector_store=_make_vector_store_mock(),
    )
    assert isinstance(service, ConversationMemoryPort)


@pytest.mark.asyncio
async def test_read_context_opens_and_closes_short_lived_session() -> None:
    factory, sessions = _make_session_factory()
    expected_ctx = MemoryReadContext(route=PipelineRoute.SNAPSHOT, cache_hit=True)
    mock_read_graph = SimpleNamespace(
        ainvoke=AsyncMock(return_value={"result": expected_ctx})
    )

    service = PersonalMemoryService(
        session_factory=factory,
        read_graph=mock_read_graph,
        cache_utils=_make_cache_mock(),
        vector_store=_make_vector_store_mock(),
    )
    req = MemoryReadRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        query="hi",
        route=PipelineRoute.SNAPSHOT,
    )
    ctx = await service.read_context(req)

    assert ctx == expected_ctx
    assert len(sessions) == 1
    assert sessions[0].closed is True
    call_config = mock_read_graph.ainvoke.call_args.kwargs["config"]
    assert call_config["configurable"]["repository"].db is sessions[0]


@pytest.mark.asyncio
async def test_record_turn_acquires_and_always_releases_lock_even_on_error() -> None:
    factory, sessions = _make_session_factory()
    cache = _make_cache_mock(lock_results=[True])
    mock_write_graph = SimpleNamespace(
        ainvoke=AsyncMock(side_effect=RuntimeError("llm failure"))
    )

    service = PersonalMemoryService(
        session_factory=factory,
        write_graph=mock_write_graph,
        cache_utils=cache,
        vector_store=_make_vector_store_mock(),
        lock_retry_delay_sec=0.0,
    )
    req = MemoryWriteRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        turn_index=1,
        assistant_message_id=uuid4(),
        user_query="Question",
        assistant_answer="Answer",
    )

    with pytest.raises(RuntimeError, match="llm failure"):
        await service.record_turn(req)

    # Lock acquired & released with the EXACT same token in finally:
    cache.acquire_memory_write_lock.assert_awaited_once()
    cache.release_memory_write_lock.assert_awaited_once()
    acquired_token = cache.acquire_memory_write_lock.call_args.kwargs["lock_token"]
    released_token = cache.release_memory_write_lock.call_args.kwargs["lock_token"]
    assert acquired_token == released_token
    assert sessions[0].rollback.await_count == 1
    assert sessions[0].closed is True


@pytest.mark.asyncio
async def test_record_turn_skips_when_lock_busy_and_retries_once_on_optimistic_lock() -> None:
    # Case 1: Lock busy after retries -> skipped cleanly without opening DB session
    factory_busy, sessions_busy = _make_session_factory()
    cache_busy = _make_cache_mock(lock_results=[False, False, False])
    mock_write_graph = SimpleNamespace(ainvoke=AsyncMock())

    svc_busy = PersonalMemoryService(
        session_factory=factory_busy,
        write_graph=mock_write_graph,
        cache_utils=cache_busy,
        vector_store=_make_vector_store_mock(),
        lock_retry_attempts=3,
        lock_retry_delay_sec=0.0,
    )
    req = MemoryWriteRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        turn_index=2,
        assistant_message_id=uuid4(),
        user_query="Check",
        assistant_answer="Checked.",
    )
    busy_res = await svc_busy.record_turn(req)
    assert busy_res.skipped is True
    assert busy_res.skip_reason == "write_lock_busy"
    assert len(sessions_busy) == 0
    cache_busy.release_memory_write_lock.assert_not_awaited()

    # Case 2: OptimisticLockError on attempt 1 -> rollback + retry once in fresh session
    factory_retry, sessions_retry = _make_session_factory()
    cache_retry = _make_cache_mock(lock_results=[True])
    ok_result = MemoryWriteResult(skipped=False, compaction_triggered=True)
    mock_write_graph_retry = SimpleNamespace(
        ainvoke=AsyncMock(
            side_effect=[OptimisticLockError("version bumped"), {"result": ok_result}]
        )
    )
    svc_retry = PersonalMemoryService(
        session_factory=factory_retry,
        write_graph=mock_write_graph_retry,
        cache_utils=cache_retry,
        vector_store=_make_vector_store_mock(),
        lock_retry_delay_sec=0.0,
    )
    retry_res = await svc_retry.record_turn(req)
    assert retry_res == ok_result
    assert len(sessions_retry) == 2
    assert sessions_retry[0].rollback.await_count == 1
    cache_retry.release_memory_write_lock.assert_awaited_once()


@pytest.mark.asyncio
async def test_on_branch_switch_syncs_postgres_qdrant_and_invalidates_redis() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    deactivated = [uuid4()]
    reactivated = [uuid4()]

    factory, sessions = _make_session_factory()
    cache = _make_cache_mock()
    vector_store = _make_vector_store_mock()
    service = PersonalMemoryService(
        session_factory=factory,
        cache_utils=cache,
        vector_store=vector_store,
    )

    with patch(
        "modules.model_memory.personal_chat.service.PersonalMemoryRepository.mark_inactive_branch_turns",
        new=AsyncMock(return_value=(deactivated, reactivated)),
    ):
        deact_out, react_out = await service.on_branch_switch(
            user_id=user_id,
            conversation_id=conv_id,
            active_assistant_message_ids=[uuid4()],
        )

    assert deact_out == deactivated
    assert react_out == reactivated
    sessions[0].commit.assert_awaited_once()
    assert vector_store.set_turns_branch_active.await_count == 2
    assert vector_store.set_turns_branch_active.call_args_list[0].kwargs["is_active"] is False
    assert vector_store.set_turns_branch_active.call_args_list[1].kwargs["is_active"] is True
    cache.invalidate_conversation_memory_cache.assert_awaited_once_with(
        conversation_id=conv_id,
        include_turns=False,
    )


@pytest.mark.asyncio
async def test_on_conversation_fork_clones_pg_indexes_qdrant_and_warms_redis() -> None:
    user_id = uuid4()
    src_conv = uuid4()
    tgt_conv = uuid4()
    cloned_topic = SimpleNamespace(
        id=uuid4(),
        conversation_id=tgt_conv,
        title="Budget Planning",
        summary_brief="Turn #1: Set Q4 budget.",
        structured_facts={"key_facts": ["Q4 budget"]},
        turn_count=1,
        last_turn_index=1,
        is_active=True,
        is_current_focus=True,
        version=1,
        last_touched_at=datetime.now(timezone.utc),
    )
    cloned_turn = SimpleNamespace(
        id=uuid4(),
        turn_index=1,
        summary="Set Q4 budget.",
        user_message_id=uuid4(),
        assistant_message_id=uuid4(),
        created_at=datetime.now(timezone.utc),
    )

    factory, sessions = _make_session_factory()
    cache = _make_cache_mock()
    vector_store = _make_vector_store_mock()
    service = PersonalMemoryService(
        session_factory=factory,
        cache_utils=cache,
        vector_store=vector_store,
    )

    with patch(
        "modules.model_memory.personal_chat.service.PersonalMemoryRepository.clone_memory_for_fork",
        new=AsyncMock(return_value=([cloned_topic], [cloned_turn])),
    ):
        briefs, turns = await service.on_conversation_fork(
            user_id=user_id,
            source_conversation_id=src_conv,
            target_conversation_id=tgt_conv,
            copied_message_id_map={uuid4(): uuid4()},
        )

    assert len(briefs) == 1
    assert briefs[0].conversation_id == tgt_conv
    assert len(turns) == 1
    sessions[0].commit.assert_awaited_once()
    vector_store.upsert_topic.assert_awaited_once()
    vector_store.upsert_turns.assert_awaited_once()
    cache.cache_memory_hot_state.assert_awaited_once()
