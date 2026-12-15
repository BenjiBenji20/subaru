from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.model import (
    ConversationTopic,
    MemoryTurn,
    MemoryTurnTopic,
)
from modules.model_memory.personal_chat.repository import (
    CompactedTurnInsert,
    OptimisticLockError,
    PersonalMemoryRepository,
)
from modules.model_memory.personal_chat.schema import TopicAction, TopicStructuredFacts
from modules.personal_chat.chat.model import MessageRole


def _scalar_result(first=None, all_items=None, one_or_none=None) -> MagicMock:
    scalars = MagicMock()
    scalars.first.return_value = first
    scalars.all.return_value = list(all_items or [])
    result = MagicMock()
    result.scalars.return_value = scalars
    result.scalar_one_or_none.return_value = one_or_none
    return result


@pytest.mark.asyncio
async def test_upsert_topic_bucket_clears_previous_focus_before_create_or_update() -> None:
    db = MagicMock()
    db.execute = AsyncMock(return_value=_scalar_result())
    db.flush = AsyncMock()
    db.add = MagicMock()

    repo = PersonalMemoryRepository(db)
    uid, cid = uuid4(), uuid4()

    created = await repo.upsert_topic_bucket(
        owner_user_id=uid,
        conversation_id=cid,
        action=TopicAction.CREATE_NEW,
        title="Memory Management",
        summary_brief="- Turn #1: Postgres primary.",
        structured_facts=TopicStructuredFacts(key_facts=["Postgres primary"]),
        added_turn_count=2,
        latest_turn_index=2,
    )

    assert isinstance(created, ConversationTopic)
    assert created.is_current_focus is True
    assert created.is_active is True
    assert created.version == 1
    assert created.qdrant_point_id == created.id
    # 1st flush after clearing old focus, 2nd flush after inserting new topic
    assert db.flush.await_count == 2
    assert db.execute.await_count == 1


@pytest.mark.asyncio
async def test_upsert_topic_bucket_raises_on_optimistic_version_mismatch() -> None:
    db = MagicMock()
    db.execute = AsyncMock(side_effect=[_scalar_result(), _scalar_result(first=None)])
    db.flush = AsyncMock()

    repo = PersonalMemoryRepository(db)
    with pytest.raises(OptimisticLockError, match="version mismatch"):
        await repo.upsert_topic_bucket(
            owner_user_id=uuid4(),
            conversation_id=uuid4(),
            action=TopicAction.UPSERT_ACTIVE,
            title="Memory",
            summary_brief="Brief",
            structured_facts=TopicStructuredFacts(),
            added_turn_count=1,
            latest_turn_index=5,
            target_topic_id=uuid4(),
            expected_version=2,
        )


@pytest.mark.asyncio
async def test_bulk_insert_compacted_turns_creates_primary_and_secondary_links() -> None:
    db = MagicMock()
    db.add_all = MagicMock()
    db.flush = AsyncMock()

    repo = PersonalMemoryRepository(db)
    primary_tid = uuid4()
    secondary_tid = uuid4()

    inserted = await repo.bulk_insert_compacted_turns(
        owner_user_id=uuid4(),
        conversation_id=uuid4(),
        turns=[
            CompactedTurnInsert(
                turn_index=1,
                user_message_id=uuid4(),
                assistant_message_id=uuid4(),
                summary="Turn 1 summary",
                original_content_hash="a" * 64,
            ),
            CompactedTurnInsert(
                turn_index=2,
                user_message_id=uuid4(),
                assistant_message_id=uuid4(),
                summary="Turn 2 summary",
                original_content_hash="b" * 64,
            ),
        ],
        primary_topic_id=primary_tid,
        secondary_topic_id=secondary_tid,
    )

    assert len(inserted) == 2
    assert all(isinstance(r, MemoryTurn) and r.qdrant_point_id == r.id for r in inserted)
    assert db.add_all.call_count == 2
    links = db.add_all.call_args_list[1].args[0]
    assert len(links) == 4
    assert all(isinstance(l, MemoryTurnTopic) for l in links)
    assert sum(1 for l in links if l.is_primary) == 2
    assert sum(1 for l in links if not l.is_primary and l.topic_id == secondary_tid) == 2


@pytest.mark.asyncio
async def test_get_uncompacted_turns_walks_active_branch_only() -> None:
    uid, cid = uuid4(), uuid4()
    now = datetime.now(timezone.utc)

    u1, a1 = uuid4(), uuid4()
    u2_dead, a2_dead = uuid4(), uuid4()
    u2_live, a2_live = uuid4(), uuid4()

    messages = [
        SimpleNamespace(id=u1, parent_message_id=None, role=MessageRole.USER, content="Q1", turn_index=1, created_at=now),
        SimpleNamespace(id=a1, parent_message_id=u1, role=MessageRole.ASSISTANT, content="A1", turn_index=1, created_at=now),
        SimpleNamespace(id=u2_dead, parent_message_id=a1, role=MessageRole.USER, content="Dead Q2", turn_index=2, created_at=now),
        SimpleNamespace(id=a2_dead, parent_message_id=u2_dead, role=MessageRole.ASSISTANT, content="Dead A2", turn_index=2, created_at=now),
        SimpleNamespace(id=u2_live, parent_message_id=a1, role=MessageRole.USER, content="Live Q2", turn_index=2, created_at=now),
        SimpleNamespace(id=a2_live, parent_message_id=u2_live, role=MessageRole.ASSISTANT, content="Live A2", turn_index=2, created_at=now),
    ]

    db = MagicMock()
    db.execute = AsyncMock(
        side_effect=[
            _scalar_result(one_or_none=a2_live),  # active_leaf_message_id
            _scalar_result(all_items=messages),   # all conversation messages
            _scalar_result(all_items=[a1]),       # a1 already compacted
        ]
    )

    repo = PersonalMemoryRepository(db)
    uncompacted = await repo.get_uncompacted_turns(uid, cid, max_turns=10)

    assert len(uncompacted) == 1
    assert uncompacted[0].assistant_message_id == a2_live
    assert uncompacted[0].user_message_id == u2_live
    assert uncompacted[0].user_query == "Live Q2"
    assert uncompacted[0].assistant_answer == "Live A2"


@pytest.mark.asyncio
async def test_cold_archive_and_branch_switch_flips() -> None:
    archived_id = uuid4()
    db = MagicMock()
    db.execute = AsyncMock(return_value=_scalar_result(all_items=[archived_id]))
    db.flush = AsyncMock()

    repo = PersonalMemoryRepository(db)
    uid, cid = uuid4(), uuid4()

    # Too early (< turn_gap) -> skips query
    assert await repo.cold_archive_stale_topics(
        owner_user_id=uid, conversation_id=cid, current_turn_index=10, turn_gap=50
    ) == []
    assert db.execute.await_count == 0

    archived = await repo.cold_archive_stale_topics(
        owner_user_id=uid, conversation_id=cid, current_turn_index=60, turn_gap=50
    )
    assert archived == [archived_id]

    # Branch flip test
    live_asst = uuid4()
    dead_asst = uuid4()
    t_live = SimpleNamespace(id=uuid4(), assistant_message_id=live_asst, is_active_branch=False)
    t_dead = SimpleNamespace(id=uuid4(), assistant_message_id=dead_asst, is_active_branch=True)
    db.execute = AsyncMock(return_value=_scalar_result(all_items=[t_live, t_dead]))

    deactivated, reactivated = await repo.mark_inactive_branch_turns(
        owner_user_id=uid,
        conversation_id=cid,
        active_assistant_message_ids=[live_asst],
    )
    assert deactivated == [t_dead.id]
    assert reactivated == [t_live.id]
    assert t_dead.is_active_branch is False
    assert t_live.is_active_branch is True
