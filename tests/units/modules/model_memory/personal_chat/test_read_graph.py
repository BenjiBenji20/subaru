from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.read_graph import build_memory_read_graph
from modules.model_memory.personal_chat.schema import (
    MemoryReadRequest,
    MemoryTurnPointer,
    MemoryTurnSummary,
    TopicBrief,
    TopicStructuredFacts,
)
from shares.route_enums import PipelineRoute


def _make_topic_orm(*, topic_id=None, conv_id=None, title="Redis Locking", brief="Turn #1: NX EX 30."):
    return SimpleNamespace(
        id=topic_id or uuid4(),
        conversation_id=conv_id or uuid4(),
        title=title,
        summary_brief=brief,
        structured_facts={"key_facts": ["NX EX 30"]},
        turn_count=2,
        last_turn_index=2,
        is_active=True,
        is_current_focus=True,
        version=1,
        last_touched_at=datetime.now(timezone.utc),
    )


def _make_mocks():
    repo = SimpleNamespace(
        get_focus_topic=AsyncMock(return_value=None),
        get_topics_by_ids=AsyncMock(return_value=[]),
        get_recent_active_turns=AsyncMock(return_value=[]),
    )
    vector_store = SimpleNamespace(
        search_memory_for_read=AsyncMock(return_value=([], [])),
    )
    pruner = SimpleNamespace(
        prune=AsyncMock(return_value=([], [], False)),
    )
    cache = SimpleNamespace(
        get_memory_focus_topic=AsyncMock(return_value=None),
        get_memory_recent_turns=AsyncMock(return_value=None),
        cache_memory_hot_state=AsyncMock(),
    )
    return repo, vector_store, pruner, cache


@pytest.mark.asyncio
async def test_snapshot_cache_hit_skips_postgres_qdrant_and_pruner() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_id = uuid4()
    turn_id = str(uuid4())

    repo, vector_store, pruner, cache = _make_mocks()
    cached_focus = TopicBrief(
        id=topic_id,
        conversation_id=conv_id,
        title="Memory Design",
        summary_brief="Turn #1: Approved Topic Buckets.",
        is_current_focus=True,
    )
    cached_turn = MemoryTurnSummary(
        turn_id=turn_id,
        turn_index=1,
        summary="Approved Topic Buckets.",
        user_query="Let's use Topic Buckets.",
        assistant_answer="Approved.",
    )
    cache.get_memory_focus_topic.return_value = cached_focus.model_dump(mode="json")
    cache.get_memory_recent_turns.return_value = [cached_turn.model_dump(mode="json")]

    graph = build_memory_read_graph(
        repository=repo,
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="Thanks!",
                route=PipelineRoute.SNAPSHOT,
            )
        }
    )

    ctx = out["result"]
    assert ctx.route == PipelineRoute.SNAPSHOT
    assert ctx.cache_hit is True
    assert len(ctx.topic_briefs) == 1
    assert ctx.topic_briefs[0].id == topic_id
    assert len(ctx.recent_turns) == 1
    assert ctx.relevant_turns == []
    assert ctx.reranker_fallback_used is False

    repo.get_focus_topic.assert_not_awaited()
    repo.get_recent_active_turns.assert_not_awaited()
    vector_store.search_memory_for_read.assert_not_awaited()
    pruner.prune.assert_not_awaited()


@pytest.mark.asyncio
async def test_snapshot_cache_miss_falls_back_to_postgres_and_rewarms_redis() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_orm = _make_topic_orm(conv_id=conv_id)
    pg_turn = MemoryTurnSummary(
        turn_id=str(uuid4()),
        turn_index=2,
        summary="Turn #2 summary",
        user_query="Check lock TTL",
        assistant_answer="TTL is 30s.",
    )

    repo, vector_store, pruner, cache = _make_mocks()
    repo.get_focus_topic.return_value = topic_orm
    repo.get_recent_active_turns.return_value = [pg_turn]

    graph = build_memory_read_graph(
        repository=repo,
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="ok",
                route=PipelineRoute.SNAPSHOT,
            )
        }
    )

    ctx = out["result"]
    assert ctx.cache_hit is False
    assert len(ctx.topic_briefs) == 1
    assert ctx.topic_briefs[0].id == topic_orm.id
    assert len(ctx.recent_turns) == 1
    cache.cache_memory_hot_state.assert_awaited_once()
    vector_store.search_memory_for_read.assert_not_awaited()
    pruner.prune.assert_not_awaited()


@pytest.mark.asyncio
async def test_working_route_excludes_recent_turns_hydrates_stale_topic_and_prunes() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_id = uuid4()
    recent_turn_id = str(uuid4())
    older_turn_id = str(uuid4())

    repo, vector_store, pruner, cache = _make_mocks()
    recent_turn = MemoryTurnSummary(
        turn_id=recent_turn_id,
        turn_index=5,
        summary="Recent turn 5",
        user_query="Latest?",
        assistant_answer="Done.",
    )
    cache.get_memory_recent_turns.return_value = [recent_turn.model_dump(mode="json")]

    # Qdrant returns a topic with an empty brief (needs PG hydration) + 1 recent duplicate + 1 older turn
    qdrant_topic = TopicBrief(
        id=topic_id,
        conversation_id=conv_id,
        title="PostgreSQL",
        summary_brief="",
        score=0.032,
    )
    qdrant_dup_recent = MemoryTurnPointer(turn_id=recent_turn_id, summary="Recent turn 5", score=0.04)
    qdrant_older = MemoryTurnPointer(
        turn_id=older_turn_id,
        turn_index=2,
        summary="Turn #2 set alembic head.",
        topic_id=topic_id,
        score=0.028,
    )
    vector_store.search_memory_for_read.return_value = (
        [qdrant_topic],
        [qdrant_dup_recent, qdrant_older],
    )

    hydrated_orm = _make_topic_orm(
        topic_id=topic_id,
        conv_id=conv_id,
        title="PostgreSQL",
        brief="Turn #2: Alembic head b856c50a4382 applied.",
    )
    repo.get_topics_by_ids.return_value = [hydrated_orm]

    async def _pass_through_prune(query, candidate_topics, candidate_turns):
        return candidate_topics, candidate_turns, True

    pruner.prune.side_effect = _pass_through_prune

    # Test configurable repository injection (service pattern)
    graph = build_memory_read_graph(
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="Which alembic revision did we apply?",
                route=PipelineRoute.SINGLE_STEP,
            )
        },
        config={"configurable": {"repository": repo}},
    )

    ctx = out["result"]
    assert ctx.route == PipelineRoute.SINGLE_STEP
    assert ctx.cache_hit is True
    assert ctx.reranker_fallback_used is True
    assert len(ctx.topic_briefs) == 1
    assert "b856c50a4382" in ctx.topic_briefs[0].summary_brief
    assert ctx.topic_briefs[0].score == pytest.approx(0.032)

    # Recent turn was passed to Qdrant exclude_turn_ids and stripped from relevant_turns
    vs_kwargs = vector_store.search_memory_for_read.call_args.kwargs
    assert vs_kwargs["exclude_turn_ids"] == [recent_turn_id]
    assert [p.turn_id for p in ctx.relevant_turns] == [older_turn_id]


@pytest.mark.asyncio
async def test_working_route_brand_new_subject_and_qdrant_error_degrade_cleanly() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    repo, vector_store, pruner, cache = _make_mocks()

    recent_turn = MemoryTurnSummary(
        turn_id=str(uuid4()),
        turn_index=1,
        summary="Talked about Qdrant.",
    )
    cache.get_memory_recent_turns.return_value = [recent_turn.model_dump(mode="json")]

    # Case 1: Pruner rejects all candidates on unrelated brand-new subject -> 0 briefs, 0 pointers
    vector_store.search_memory_for_read.return_value = (
        [TopicBrief(id=uuid4(), conversation_id=conv_id, title="Qdrant", summary_brief="Vector DB.")],
        [MemoryTurnPointer(turn_id=str(uuid4()), summary="Qdrant setup.")],
    )
    pruner.prune.return_value = ([], [], False)

    graph = build_memory_read_graph(
        repository=repo,
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="How do I bake sourdough bread?",
                route=PipelineRoute.AGENTIC,
            )
        }
    )
    ctx = out["result"]
    assert ctx.topic_briefs == []
    assert ctx.relevant_turns == []
    assert len(ctx.recent_turns) == 1

    # Case 2: Qdrant raises RuntimeError -> graceful degradation with recent turns preserved
    vector_store.search_memory_for_read.side_effect = RuntimeError("qdrant unavailable")
    out_degraded = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="Check Qdrant status",
                route=PipelineRoute.MULTI_STEP,
            )
        }
    )
    ctx_degraded = out_degraded["result"]
    assert ctx_degraded.topic_briefs == []
    assert ctx_degraded.relevant_turns == []
    assert len(ctx_degraded.recent_turns) == 1
