from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.repository import UncompactedTurnRecord
from modules.model_memory.personal_chat.schema import (
    MemoryTurnSummary,
    MemoryWriteRequest,
    SummarizerOutput,
    TopicAction,
    TopicStructuredFacts,
    TurnSummaryItem,
)
from modules.model_memory.personal_chat.topic_drift import TopicDriftEngine
from modules.model_memory.personal_chat.write_graph import build_memory_write_graph


def _make_topic_orm(
    *,
    topic_id=None,
    conv_id=None,
    title="Memory Architecture",
    brief="Turn #1: Approved Topic Buckets.",
    is_current_focus=True,
    version=2,
):
    return SimpleNamespace(
        id=topic_id or uuid4(),
        conversation_id=conv_id or uuid4(),
        title=title,
        summary_brief=brief,
        structured_facts={"key_facts": ["Topic Buckets"]},
        turn_count=2,
        last_turn_index=2,
        is_active=True,
        is_current_focus=is_current_focus,
        version=version,
        last_touched_at=datetime.now(timezone.utc),
    )


def _make_mocks():
    db = SimpleNamespace(
        commit=AsyncMock(),
        rollback=AsyncMock(),
    )
    repo = SimpleNamespace(
        db=db,
        turn_exists_for_assistant_message=AsyncMock(return_value=False),
        get_uncompacted_turns=AsyncMock(return_value=[]),
        get_focus_topic=AsyncMock(return_value=None),
        get_topics_by_ids=AsyncMock(return_value=[]),
        get_recent_active_turns=AsyncMock(return_value=[]),
        upsert_topic_bucket=AsyncMock(),
        append_secondary_bridge_note=AsyncMock(return_value=None),
        bulk_insert_compacted_turns=AsyncMock(return_value=[]),
        cold_archive_stale_topics=AsyncMock(return_value=[]),
    )
    vector_store = SimpleNamespace(
        search_topic_candidates=AsyncMock(return_value=[]),
        upsert_topic=AsyncMock(),
        upsert_turns=AsyncMock(),
    )
    summarizer = SimpleNamespace(
        summarize=AsyncMock(),
    )
    cache = SimpleNamespace(
        cache_memory_hot_state=AsyncMock(),
        cache_memory_turn_details=AsyncMock(),
    )
    return repo, vector_store, summarizer, cache


@pytest.mark.asyncio
async def test_write_graph_skips_already_recorded_assistant_message() -> None:
    repo, vector_store, summarizer, cache = _make_mocks()
    repo.turn_exists_for_assistant_message.return_value = True

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=uuid4(),
                conversation_id=uuid4(),
                turn_index=1,
                assistant_message_id=uuid4(),
                user_query="Hello",
                assistant_answer="Hi there!",
            )
        }
    )

    res = out["result"]
    assert res.skipped is True
    assert res.compaction_triggered is False
    assert res.skip_reason == "assistant_message_already_recorded"
    summarizer.summarize.assert_not_awaited()
    repo.db.commit.assert_not_awaited()
    cache.cache_memory_hot_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_write_graph_below_token_threshold_refreshes_redis_only_without_llm() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    asst_msg_id = uuid4()

    repo, vector_store, summarizer, cache = _make_mocks()
    repo.get_uncompacted_turns.return_value = [
        UncompactedTurnRecord(
            turn_index=1,
            user_message_id=uuid4(),
            assistant_message_id=asst_msg_id,
            user_query="Hi!",
            assistant_answer="Hello! How can I help?",
        )
    ]
    repo.get_recent_active_turns.return_value = [
        MemoryTurnSummary(turn_id=str(asst_msg_id), turn_index=1, summary="Greeting")
    ]

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=user_id,
                conversation_id=conv_id,
                turn_index=1,
                assistant_message_id=asst_msg_id,
                user_query="Hi!",
                assistant_answer="Hello! How can I help?",
            )
        }
    )

    res = out["result"]
    assert res.skipped is False
    assert res.compaction_triggered is False
    summarizer.summarize.assert_not_awaited()
    repo.db.commit.assert_not_awaited()
    vector_store.upsert_topic.assert_not_awaited()
    cache.cache_memory_hot_state.assert_awaited_once()


@pytest.mark.asyncio
async def test_write_graph_token_threshold_compacts_batch_commits_and_syncs() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    focus_id = uuid4()
    secondary_id = uuid4()
    archived_id = uuid4()
    asst_1 = uuid4()
    asst_2 = uuid4()
    persisted_turn_1 = uuid4()
    persisted_turn_2 = uuid4()

    repo, vector_store, summarizer, cache = _make_mocks()
    focus_orm = _make_topic_orm(topic_id=focus_id, conv_id=conv_id, version=4)
    secondary_orm = _make_topic_orm(
        topic_id=secondary_id,
        conv_id=conv_id,
        title="Redis Cache",
        brief="Turn #1: 24h TTL.",
        is_current_focus=False,
        version=1,
    )

    long_text = "PostgreSQL indexing and Redis TTL discussion details. " * 45
    repo.get_focus_topic.return_value = focus_orm
    repo.get_uncompacted_turns.return_value = [
        UncompactedTurnRecord(
            turn_index=5,
            user_message_id=uuid4(),
            assistant_message_id=asst_1,
            user_query=long_text,
            assistant_answer=long_text,
        ),
        UncompactedTurnRecord(
            turn_index=6,
            user_message_id=uuid4(),
            assistant_message_id=asst_2,
            user_query=long_text,
            assistant_answer=long_text,
        ),
    ]
    vector_store.search_topic_candidates.return_value = [
        (focus_id, 0.86),
        (secondary_id, 0.62),
    ]
    repo.get_topics_by_ids.return_value = [focus_orm, secondary_orm]

    summarizer.summarize.return_value = SummarizerOutput(
        turn_summaries=[
            TurnSummaryItem(turn_index=5, summary="Turn #5 finalized Postgres indexes."),
            TurnSummaryItem(turn_index=6, summary="Turn #6 linked Redis 24h TTL."),
        ],
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=focus_id,
        topic_title="Memory Architecture",
        updated_summary_brief="Turn #5: Finalized Postgres indexes.\nTurn #6: Linked Redis 24h TTL.",
        updated_structured_facts=TopicStructuredFacts(key_facts=["24h TTL"]),
        secondary_topic_id=secondary_id,
        secondary_bridge_note="Linked Postgres compaction to Redis 24h TTL refresh.",
    )

    updated_focus_orm = _make_topic_orm(
        topic_id=focus_id,
        conv_id=conv_id,
        brief="Turn #5: Finalized Postgres indexes.\nTurn #6: Linked Redis 24h TTL.",
        version=5,
    )
    repo.upsert_topic_bucket.return_value = updated_focus_orm
    repo.append_secondary_bridge_note.return_value = secondary_orm
    repo.bulk_insert_compacted_turns.return_value = [
        SimpleNamespace(
            id=persisted_turn_1,
            turn_index=5,
            summary="Turn #5 finalized Postgres indexes.",
            user_message_id=None,
            assistant_message_id=asst_1,
            created_at=datetime.now(timezone.utc),
        ),
        SimpleNamespace(
            id=persisted_turn_2,
            turn_index=6,
            summary="Turn #6 linked Redis 24h TTL.",
            user_message_id=None,
            assistant_message_id=asst_2,
            created_at=datetime.now(timezone.utc),
        ),
    ]
    repo.cold_archive_stale_topics.return_value = [archived_id]
    repo.get_recent_active_turns.return_value = [
        MemoryTurnSummary(turn_id=str(persisted_turn_2), turn_index=6, summary="Turn #6")
    ]

    graph = build_memory_write_graph(
        vector_store=vector_store,
        drift_engine=TopicDriftEngine(),
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=user_id,
                conversation_id=conv_id,
                turn_index=6,
                assistant_message_id=asst_2,
                user_query=long_text,
                assistant_answer=long_text,
                compaction_token_threshold=600,
            )
        },
        config={"configurable": {"repository": repo}},
    )

    res = out["result"]
    assert res.skipped is False
    assert res.compaction_triggered is True
    assert res.turn_id == persisted_turn_2
    assert res.compacted_turn_ids == [persisted_turn_1, persisted_turn_2]
    assert res.primary_topic_id == focus_id
    assert res.secondary_topic_id == secondary_id
    assert res.topic_action_applied == TopicAction.UPSERT_ACTIVE
    assert res.dedup_converted_to_upsert is False
    assert res.cold_archived_topic_ids == [archived_id]

    # Optimistic lock version passed from hydrated candidate
    assert repo.upsert_topic_bucket.call_args.kwargs["expected_version"] == 4
    repo.append_secondary_bridge_note.assert_awaited_once()
    repo.db.commit.assert_awaited_once()
    assert vector_store.upsert_topic.await_count == 2  # primary + secondary bridge topic
    vector_store.upsert_turns.assert_awaited_once()
    cache.cache_memory_hot_state.assert_awaited_once()
    cache.cache_memory_turn_details.assert_awaited_once()


@pytest.mark.asyncio
async def test_write_graph_drift_flush_flushes_prior_uncompacted_turns_cleanly() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    focus_id = uuid4()
    old_asst = uuid4()
    new_drifted_asst = uuid4()
    persisted_old_turn_id = uuid4()

    repo, vector_store, summarizer, cache = _make_mocks()
    focus_orm = _make_topic_orm(topic_id=focus_id, conv_id=conv_id, version=2)
    repo.get_focus_topic.return_value = focus_orm
    repo.get_uncompacted_turns.return_value = [
        UncompactedTurnRecord(
            turn_index=3,
            user_message_id=uuid4(),
            assistant_message_id=old_asst,
            user_query="Let's keep TTL at 24h.",
            assistant_answer="Noted, 24h TTL.",
        ),
        UncompactedTurnRecord(
            turn_index=4,
            user_message_id=uuid4(),
            assistant_message_id=new_drifted_asst,
            user_query="Completely unrelated: how do CSS viewports work?",
            assistant_answer="CSS viewports define the visible area.",
        ),
    ]

    # First search (drift-flush check on Turn 4): similarity 0.28 < 0.55!
    # Second search (fetch_topic_candidates on Turn 3): similarity 0.88 to focus!
    vector_store.search_topic_candidates.side_effect = [
        [(focus_id, 0.28)],
        [(focus_id, 0.88)],
    ]
    repo.get_topics_by_ids.return_value = [focus_orm]

    summarizer.summarize.return_value = SummarizerOutput(
        turn_summaries=[TurnSummaryItem(turn_index=3, summary="Set Redis TTL to 24h.")],
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=focus_id,
        topic_title="Memory Architecture",
        updated_summary_brief="Turn #3: Set Redis TTL to 24h.",
    )
    repo.upsert_topic_bucket.return_value = focus_orm
    repo.bulk_insert_compacted_turns.return_value = [
        SimpleNamespace(
            id=persisted_old_turn_id,
            turn_index=3,
            summary="Set Redis TTL to 24h.",
            user_message_id=None,
            assistant_message_id=old_asst,
            created_at=datetime.now(timezone.utc),
        )
    ]

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=user_id,
                conversation_id=conv_id,
                turn_index=4,
                assistant_message_id=new_drifted_asst,
                user_query="Completely unrelated: how do CSS viewports work?",
                assistant_answer="CSS viewports define the visible area.",
            )
        }
    )

    res = out["result"]
    assert res.compaction_triggered is True
    # Only Turn #3 was flushed into the old topic; Turn #4 remains clean for the new topic
    assert res.compacted_turn_ids == [persisted_old_turn_id]
    assert res.turn_id is None
    summarized_indices = [
        t.turn_index for t in summarizer.summarize.call_args.args[0].turns
    ]
    assert summarized_indices == [3]


@pytest.mark.asyncio
async def test_write_graph_semantic_dedup_converts_create_new_to_upsert_existing() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    focus_id = uuid4()
    existing_dup_id = uuid4()
    asst_id = uuid4()
    persisted_turn_id = uuid4()

    repo, vector_store, summarizer, cache = _make_mocks()
    focus_orm = _make_topic_orm(topic_id=focus_id, conv_id=conv_id, version=1)
    existing_dup_orm = _make_topic_orm(
        topic_id=existing_dup_id,
        conv_id=conv_id,
        title="Qdrant Vector Setup",
        brief="Turn #1: Configured dense + bm25.",
        is_current_focus=False,
        version=7,
    )
    repo.get_focus_topic.return_value = focus_orm
    repo.get_uncompacted_turns.return_value = [
        UncompactedTurnRecord(
            turn_index=8,
            user_message_id=uuid4(),
            assistant_message_id=asst_id,
            user_query="Let's tune Qdrant BM25 weights.",
            assistant_answer="We use k=60 and weights=[1.3, 0.7].",
        )
    ]

    # 1. Drift check -> 0.30 < 0.55 triggers compaction
    # 2. Candidate fetch -> low scores so LLM proposes CREATE_NEW
    # 3. Semantic dedup -> 0.91 >= 0.85 matches existing_dup_id!
    vector_store.search_topic_candidates.side_effect = [
        [(focus_id, 0.30)],
        [(focus_id, 0.30)],
        [(existing_dup_id, 0.91)],
    ]
    repo.get_topics_by_ids.side_effect = [
        [focus_orm],
        [existing_dup_orm],
    ]

    summarizer.summarize.return_value = SummarizerOutput(
        turn_summaries=[TurnSummaryItem(turn_index=8, summary="Tuned Qdrant BM25 weights.")],
        topic_action=TopicAction.CREATE_NEW,
        target_topic_id=None,
        topic_title="Qdrant BM25 Configuration",
        updated_summary_brief="Turn #8: Qdrant RRF uses k=60, weights=[1.3, 0.7].",
    )
    repo.upsert_topic_bucket.return_value = existing_dup_orm
    repo.bulk_insert_compacted_turns.return_value = [
        SimpleNamespace(
            id=persisted_turn_id,
            turn_index=8,
            summary="Tuned Qdrant BM25 weights.",
            user_message_id=None,
            assistant_message_id=asst_id,
            created_at=datetime.now(timezone.utc),
        )
    ]

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=user_id,
                conversation_id=conv_id,
                turn_index=8,
                assistant_message_id=asst_id,
                user_query="Let's tune Qdrant BM25 weights.",
                assistant_answer="We use k=60 and weights=[1.3, 0.7].",
            )
        }
    )

    res = out["result"]
    assert res.dedup_converted_to_upsert is True
    assert res.topic_action_applied == TopicAction.UPSERT_EXISTING
    assert res.primary_topic_id == existing_dup_id
    upsert_kwargs = repo.upsert_topic_bucket.call_args.kwargs
    assert upsert_kwargs["action"] == TopicAction.UPSERT_EXISTING
    assert upsert_kwargs["target_topic_id"] == existing_dup_id
    assert upsert_kwargs["expected_version"] == 7


@pytest.mark.asyncio
async def test_write_graph_rolls_back_postgres_on_commit_error() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    asst_id = uuid4()

    repo, vector_store, summarizer, cache = _make_mocks()
    big_text = "Detailed architecture discussion content. " * 60
    repo.get_uncompacted_turns.return_value = [
        UncompactedTurnRecord(
            turn_index=1,
            user_message_id=uuid4(),
            assistant_message_id=asst_id,
            user_query=big_text,
            assistant_answer=big_text,
        )
    ]
    summarizer.summarize.return_value = SummarizerOutput(
        turn_summaries=[TurnSummaryItem(turn_index=1, summary="Discussed architecture.")],
        topic_action=TopicAction.CREATE_NEW,
        target_topic_id=None,
        topic_title="Architecture",
        updated_summary_brief="Turn #1: Discussed architecture.",
    )
    repo.upsert_topic_bucket.side_effect = RuntimeError("db error")

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        summarizer=summarizer,
        cache_utils=cache,
    )
    with pytest.raises(RuntimeError, match="db error"):
        await graph.ainvoke(
            {
                "request": MemoryWriteRequest(
                    user_id=user_id,
                    conversation_id=conv_id,
                    turn_index=1,
                    assistant_message_id=asst_id,
                    user_query=big_text,
                    assistant_answer=big_text,
                    compaction_token_threshold=600,
                )
            }
        )

    repo.db.rollback.assert_awaited_once()
    repo.db.commit.assert_not_awaited()
    vector_store.upsert_topic.assert_not_awaited()
