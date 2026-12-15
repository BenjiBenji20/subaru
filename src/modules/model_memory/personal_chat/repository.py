from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence
from uuid import UUID

from sqlalchemy import and_, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from base.postgres_base import generate_uuid
from modules.model_memory.personal_chat.model import (
    ConversationTopic,
    MemoryTurn,
    MemoryTurnTopic,
)
from modules.model_memory.personal_chat.schema import (
    MemoryTurnSummary,
    TopicAction,
    TopicStructuredFacts,
)
from modules.personal_chat.chat.model import Conversation, Message, MessageRole


class OptimisticLockError(RuntimeError):
    """Raised when a concurrent update bumps `conversation_topics.version` before flush."""


@dataclass(slots=True)
class UncompactedTurnRecord:
    """Active-branch user/assistant message pair not yet compacted into `memory.memory_turns`."""

    turn_index: int
    user_message_id: UUID | None
    assistant_message_id: UUID
    user_query: str
    assistant_answer: str
    created_at: datetime | None = None


@dataclass(slots=True)
class CompactedTurnInsert:
    """Payload for persisting one compacted turn into `memory.memory_turns`."""

    turn_index: int
    user_message_id: UUID | None
    assistant_message_id: UUID | None
    summary: str
    original_content_hash: str


class PersonalMemoryRepository:
    """Async SQLAlchemy 2.0 flush-only repository for Personal Conversational Memory."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Read Operations (Strictly Scoped by owner_user_id + conversation_id)
    # ------------------------------------------------------------------

    async def get_focus_topic(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> ConversationTopic | None:
        stmt = (
            select(ConversationTopic)
            .where(
                ConversationTopic.owner_user_id == owner_user_id,
                ConversationTopic.conversation_id == conversation_id,
                ConversationTopic.is_current_focus.is_(True),
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_topics_by_ids(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_ids: Sequence[UUID],
    ) -> list[ConversationTopic]:
        if not topic_ids:
            return []
        unique_ids = list(dict.fromkeys(topic_ids))
        stmt = select(ConversationTopic).where(
            ConversationTopic.owner_user_id == owner_user_id,
            ConversationTopic.conversation_id == conversation_id,
            ConversationTopic.id.in_(unique_ids),
        )
        result = await self.db.execute(stmt)
        rows_by_id = {row.id: row for row in result.scalars().all()}
        return [rows_by_id[tid] for tid in unique_ids if tid in rows_by_id]

    async def turn_exists_for_assistant_message(
        self,
        conversation_id: UUID,
        assistant_message_id: UUID,
    ) -> bool:
        stmt = (
            select(MemoryTurn.id)
            .where(
                MemoryTurn.conversation_id == conversation_id,
                MemoryTurn.assistant_message_id == assistant_message_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def get_recent_active_turns(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 3,
    ) -> list[MemoryTurnSummary]:
        """Return up to `limit` latest active-branch turns (oldest first), merging compacted + uncompacted."""
        if limit < 1:
            return []

        stmt = (
            select(MemoryTurn)
            .options(selectinload(MemoryTurn.topic_links))
            .where(
                MemoryTurn.owner_user_id == owner_user_id,
                MemoryTurn.conversation_id == conversation_id,
                MemoryTurn.is_active_branch.is_(True),
            )
            .order_by(MemoryTurn.turn_index.desc())
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        compacted_rows = list(result.scalars().all())

        msg_ids: list[UUID] = []
        for row in compacted_rows:
            if row.user_message_id is not None:
                msg_ids.append(row.user_message_id)
            if row.assistant_message_id is not None:
                msg_ids.append(row.assistant_message_id)

        messages_by_id = await self._fetch_messages_by_ids(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            message_ids=msg_ids,
        )

        combined: dict[int, MemoryTurnSummary] = {}
        for row in compacted_rows:
            ordered_links = sorted(
                row.topic_links or [],
                key=lambda link: (not link.is_primary, str(link.topic_id)),
            )
            user_msg = messages_by_id.get(row.user_message_id) if row.user_message_id else None
            asst_msg = (
                messages_by_id.get(row.assistant_message_id)
                if row.assistant_message_id
                else None
            )
            combined[row.turn_index] = MemoryTurnSummary(
                turn_id=str(row.id),
                turn_index=row.turn_index,
                summary=row.summary,
                user_query=user_msg.content if user_msg else None,
                assistant_answer=asst_msg.content if asst_msg else None,
                user_message_id=row.user_message_id,
                assistant_message_id=row.assistant_message_id,
                topic_ids=[link.topic_id for link in ordered_links],
                created_at=row.created_at,
            )

        # Include any newer uncompacted turns so turns before the 600-token flush remain visible
        uncompacted = await self.get_uncompacted_turns(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            max_turns=limit,
        )
        for item in uncompacted:
            if item.turn_index not in combined:
                clip_summary = self._short_preview(item.user_query, item.assistant_answer)
                combined[item.turn_index] = MemoryTurnSummary(
                    turn_id=str(item.assistant_message_id),
                    turn_index=item.turn_index,
                    summary=clip_summary,
                    user_query=item.user_query,
                    assistant_answer=item.assistant_answer,
                    user_message_id=item.user_message_id,
                    assistant_message_id=item.assistant_message_id,
                    topic_ids=[],
                    created_at=item.created_at,
                )

        ordered = [combined[idx] for idx in sorted(combined.keys())]
        return ordered[-limit:]

    async def get_uncompacted_turns(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        max_turns: int = 10,
    ) -> list[UncompactedTurnRecord]:
        """Walk the active conversation branch and return user/assistant pairs not yet in `memory_turns`."""
        if max_turns < 1:
            return []

        conv_stmt = (
            select(Conversation.active_leaf_message_id)
            .where(
                Conversation.id == conversation_id,
                Conversation.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        leaf_id = (await self.db.execute(conv_stmt)).scalar_one_or_none()

        msg_stmt = (
            select(Message)
            .where(
                Message.conversation_id == conversation_id,
                Message.owner_user_id == owner_user_id,
            )
            .order_by(Message.created_at.asc())
        )
        all_messages = list((await self.db.execute(msg_stmt)).scalars().all())
        if not all_messages:
            return []

        active_path = self._resolve_active_branch_messages(all_messages, leaf_id)
        if not active_path:
            return []

        compacted_stmt = select(MemoryTurn.assistant_message_id).where(
            MemoryTurn.conversation_id == conversation_id,
            MemoryTurn.owner_user_id == owner_user_id,
            MemoryTurn.assistant_message_id.is_not(None),
        )
        compacted_asst_ids = {
            mid for mid in (await self.db.execute(compacted_stmt)).scalars().all() if mid is not None
        }

        msg_by_id = {m.id: m for m in active_path}
        uncompacted: list[UncompactedTurnRecord] = []
        turn_counter = 0

        for idx, msg in enumerate(active_path):
            if msg.role != MessageRole.ASSISTANT:
                continue
            turn_counter += 1
            if msg.id in compacted_asst_ids:
                continue

            parent_user = msg_by_id.get(msg.parent_message_id) if msg.parent_message_id else None
            if parent_user is None and idx > 0 and active_path[idx - 1].role == MessageRole.USER:
                parent_user = active_path[idx - 1]
            if parent_user is not None and parent_user.role != MessageRole.USER:
                parent_user = None

            resolved_turn_index = msg.turn_index if msg.turn_index >= 1 else turn_counter
            uncompacted.append(
                UncompactedTurnRecord(
                    turn_index=resolved_turn_index,
                    user_message_id=parent_user.id if parent_user else None,
                    assistant_message_id=msg.id,
                    user_query=parent_user.content if parent_user else "",
                    assistant_answer=msg.content,
                    created_at=msg.created_at,
                )
            )

        return uncompacted[-max_turns:]

    async def get_turn_details_by_ids_or_indices(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        turn_ids: Sequence[UUID] | None = None,
        turn_indices: Sequence[int] | None = None,
    ) -> list[MemoryTurnSummary]:
        """Batch-fetch active-branch compacted turns joined with raw `chat.messages` (zero N+1)."""
        conditions = []
        if turn_ids:
            conditions.append(MemoryTurn.id.in_(list(dict.fromkeys(turn_ids))))
        if turn_indices:
            conditions.append(MemoryTurn.turn_index.in_(list(dict.fromkeys(turn_indices))))
        if not conditions:
            return []

        stmt = (
            select(MemoryTurn)
            .options(selectinload(MemoryTurn.topic_links))
            .where(
                MemoryTurn.owner_user_id == owner_user_id,
                MemoryTurn.conversation_id == conversation_id,
                MemoryTurn.is_active_branch.is_(True),
                or_(*conditions),
            )
            .order_by(MemoryTurn.turn_index.asc())
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        if not rows:
            return []

        msg_ids: list[UUID] = []
        for row in rows:
            if row.user_message_id is not None:
                msg_ids.append(row.user_message_id)
            if row.assistant_message_id is not None:
                msg_ids.append(row.assistant_message_id)

        messages_by_id = await self._fetch_messages_by_ids(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            message_ids=msg_ids,
        )

        details: list[MemoryTurnSummary] = []
        for row in rows:
            ordered_links = sorted(
                row.topic_links or [],
                key=lambda link: (not link.is_primary, str(link.topic_id)),
            )
            user_msg = messages_by_id.get(row.user_message_id) if row.user_message_id else None
            asst_msg = (
                messages_by_id.get(row.assistant_message_id)
                if row.assistant_message_id
                else None
            )
            details.append(
                MemoryTurnSummary(
                    turn_id=str(row.id),
                    turn_index=row.turn_index,
                    summary=row.summary,
                    user_query=user_msg.content if user_msg else None,
                    assistant_answer=asst_msg.content if asst_msg else None,
                    user_message_id=row.user_message_id,
                    assistant_message_id=row.assistant_message_id,
                    topic_ids=[link.topic_id for link in ordered_links],
                    created_at=row.created_at,
                )
            )
        return details

    # ------------------------------------------------------------------
    # Write Operations (Flush-Only; Commit/Rollback Owned by Caller)
    # ------------------------------------------------------------------

    async def upsert_topic_bucket(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        action: TopicAction,
        title: str,
        summary_brief: str,
        structured_facts: TopicStructuredFacts,
        added_turn_count: int,
        latest_turn_index: int,
        target_topic_id: UUID | None = None,
        expected_version: int | None = None,
    ) -> ConversationTopic:
        """Create or optimistically update a Topic Bucket while preserving single-focus uniqueness."""
        now_utc = datetime.now(timezone.utc)

        # Always clear previous focus row and flush BEFORE setting focus on a target row
        # so partial unique index `ix_mem_topics_conv_focus` never raises UniqueViolationError.
        clear_stmt = (
            update(ConversationTopic)
            .where(
                ConversationTopic.conversation_id == conversation_id,
                ConversationTopic.owner_user_id == owner_user_id,
                ConversationTopic.is_current_focus.is_(True),
            )
            .values(is_current_focus=False)
        )
        await self.db.execute(clear_stmt)
        await self.db.flush()

        if action == TopicAction.CREATE_NEW or target_topic_id is None:
            topic_id = generate_uuid()
            topic = ConversationTopic(
                id=topic_id,
                conversation_id=conversation_id,
                owner_user_id=owner_user_id,
                title=title[:160],
                summary_brief=summary_brief,
                structured_facts=structured_facts.model_dump(),
                turn_count=max(0, added_turn_count),
                last_turn_index=max(0, latest_turn_index),
                qdrant_point_id=topic_id,
                is_active=True,
                is_current_focus=True,
                version=1,
                last_touched_at=now_utc,
            )
            self.db.add(topic)
            await self.db.flush()
            return topic

        where_clauses = [
            ConversationTopic.id == target_topic_id,
            ConversationTopic.conversation_id == conversation_id,
            ConversationTopic.owner_user_id == owner_user_id,
        ]
        if expected_version is not None:
            where_clauses.append(ConversationTopic.version == expected_version)

        upd_stmt = (
            update(ConversationTopic)
            .where(and_(*where_clauses))
            .values(
                title=title[:160],
                summary_brief=summary_brief,
                structured_facts=structured_facts.model_dump(),
                turn_count=ConversationTopic.turn_count + max(0, added_turn_count),
                last_turn_index=latest_turn_index,
                is_active=True,
                is_current_focus=True,
                version=ConversationTopic.version + 1,
                last_touched_at=now_utc,
            )
            .returning(ConversationTopic)
        )
        updated = (await self.db.execute(upd_stmt)).scalars().first()
        if updated is None:
            raise OptimisticLockError(
                f"Topic {target_topic_id} could not be updated (missing or version mismatch)."
            )
        await self.db.flush()
        return updated

    async def append_secondary_bridge_note(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID,
        note: str,
        turn_index: int,
    ) -> ConversationTopic | None:
        """Append a concise cross-topic bridge note to a secondary Topic Bucket."""
        cleaned = (note or "").strip()
        if not cleaned:
            return None

        topics = await self.get_topics_by_ids(owner_user_id, conversation_id, [topic_id])
        if not topics:
            return None

        topic = topics[0]
        bullet = (
            cleaned
            if cleaned.startswith("- ") or cleaned.startswith("Turn #")
            else f"- Turn #{turn_index}: {cleaned}"
        )
        prefix = (topic.summary_brief or "").strip()
        topic.summary_brief = f"{prefix}\n{bullet}" if prefix else bullet
        topic.last_turn_index = max(topic.last_turn_index, turn_index)
        topic.last_touched_at = datetime.now(timezone.utc)
        topic.version += 1
        self.db.add(topic)
        await self.db.flush()
        return topic

    async def bulk_insert_compacted_turns(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        turns: Sequence[CompactedTurnInsert],
        primary_topic_id: UUID,
        secondary_topic_id: UUID | None = None,
    ) -> list[MemoryTurn]:
        """Insert compacted MemoryTurn rows and their primary (+ optional secondary) topic links."""
        if not turns:
            return []

        turn_rows: list[MemoryTurn] = []
        for item in turns:
            turn_id = generate_uuid()
            turn_rows.append(
                MemoryTurn(
                    id=turn_id,
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    user_message_id=item.user_message_id,
                    assistant_message_id=item.assistant_message_id,
                    turn_index=item.turn_index,
                    summary=item.summary,
                    original_content_hash=item.original_content_hash,
                    qdrant_point_id=turn_id,
                    is_active_branch=True,
                )
            )

        self.db.add_all(turn_rows)
        await self.db.flush()

        links: list[MemoryTurnTopic] = []
        for row in turn_rows:
            links.append(
                MemoryTurnTopic(
                    turn_id=row.id,
                    topic_id=primary_topic_id,
                    is_primary=True,
                )
            )
            if secondary_topic_id is not None and secondary_topic_id != primary_topic_id:
                links.append(
                    MemoryTurnTopic(
                        turn_id=row.id,
                        topic_id=secondary_topic_id,
                        is_primary=False,
                    )
                )

        self.db.add_all(links)
        await self.db.flush()
        return turn_rows

    async def cold_archive_stale_topics(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        current_turn_index: int,
        turn_gap: int = 50,
    ) -> list[UUID]:
        """Mark non-focus topics untouched for >= `turn_gap` turns as `is_active = False`."""
        cutoff = current_turn_index - turn_gap
        if cutoff < 0:
            return []

        stmt = (
            update(ConversationTopic)
            .where(
                ConversationTopic.owner_user_id == owner_user_id,
                ConversationTopic.conversation_id == conversation_id,
                ConversationTopic.is_active.is_(True),
                ConversationTopic.is_current_focus.is_(False),
                ConversationTopic.last_turn_index <= cutoff,
            )
            .values(is_active=False)
            .returning(ConversationTopic.id)
        )
        archived_ids = list((await self.db.execute(stmt)).scalars().all())
        await self.db.flush()
        return archived_ids

    async def mark_inactive_branch_turns(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        active_assistant_message_ids: Sequence[UUID],
    ) -> tuple[list[UUID], list[UUID]]:
        """Sync `is_active_branch` after a Message Branch switch.

        Returns `(deactivated_turn_ids, reactivated_turn_ids)` for Qdrant payload sync.
        """
        active_set = set(active_assistant_message_ids)
        stmt = select(MemoryTurn).where(
            MemoryTurn.owner_user_id == owner_user_id,
            MemoryTurn.conversation_id == conversation_id,
        )
        rows = list((await self.db.execute(stmt)).scalars().all())

        deactivated: list[UUID] = []
        reactivated: list[UUID] = []
        for row in rows:
            should_be_active = (
                row.assistant_message_id in active_set
                if row.assistant_message_id is not None
                else False
            )
            if row.is_active_branch and not should_be_active:
                row.is_active_branch = False
                deactivated.append(row.id)
            elif not row.is_active_branch and should_be_active:
                row.is_active_branch = True
                reactivated.append(row.id)

        if deactivated or reactivated:
            await self.db.flush()
        return deactivated, reactivated

    async def clone_memory_for_fork(
        self,
        *,
        owner_user_id: UUID,
        source_conversation_id: UUID,
        target_conversation_id: UUID,
        copied_message_id_map: dict[UUID, UUID],
    ) -> tuple[list[ConversationTopic], list[MemoryTurn]]:
        """Clone active-branch topics, turns, and links into a Copy-on-Fork conversation."""
        copied_source_msg_ids = set(copied_message_id_map.keys())
        if not copied_source_msg_ids:
            return [], []

        turns_stmt = (
            select(MemoryTurn)
            .options(selectinload(MemoryTurn.topic_links))
            .where(
                MemoryTurn.owner_user_id == owner_user_id,
                MemoryTurn.conversation_id == source_conversation_id,
                MemoryTurn.is_active_branch.is_(True),
                MemoryTurn.assistant_message_id.in_(copied_source_msg_ids),
            )
            .order_by(MemoryTurn.turn_index.asc())
        )
        source_turns = list((await self.db.execute(turns_stmt)).scalars().all())
        if not source_turns:
            return [], []

        referenced_topic_ids = {
            link.topic_id for turn in source_turns for link in (turn.topic_links or [])
        }
        source_topics = await self.get_topics_by_ids(
            owner_user_id=owner_user_id,
            conversation_id=source_conversation_id,
            topic_ids=list(referenced_topic_ids),
        )

        topic_id_map: dict[UUID, UUID] = {}
        cloned_topics: list[ConversationTopic] = []
        for src_topic in source_topics:
            new_tid = generate_uuid()
            topic_id_map[src_topic.id] = new_tid
            cloned_topics.append(
                ConversationTopic(
                    id=new_tid,
                    conversation_id=target_conversation_id,
                    owner_user_id=owner_user_id,
                    title=src_topic.title,
                    summary_brief=src_topic.summary_brief,
                    structured_facts=dict(src_topic.structured_facts or {}),
                    turn_count=src_topic.turn_count,
                    last_turn_index=src_topic.last_turn_index,
                    qdrant_point_id=new_tid,
                    is_active=src_topic.is_active,
                    is_current_focus=src_topic.is_current_focus,
                    version=1,
                    last_touched_at=src_topic.last_touched_at,
                )
            )

        self.db.add_all(cloned_topics)
        await self.db.flush()

        cloned_turns: list[MemoryTurn] = []
        cloned_links: list[MemoryTurnTopic] = []
        for src_turn in source_turns:
            new_turn_id = generate_uuid()
            cloned_turns.append(
                MemoryTurn(
                    id=new_turn_id,
                    conversation_id=target_conversation_id,
                    owner_user_id=owner_user_id,
                    user_message_id=(
                        copied_message_id_map.get(src_turn.user_message_id)
                        if src_turn.user_message_id
                        else None
                    ),
                    assistant_message_id=(
                        copied_message_id_map.get(src_turn.assistant_message_id)
                        if src_turn.assistant_message_id
                        else None
                    ),
                    turn_index=src_turn.turn_index,
                    summary=src_turn.summary,
                    original_content_hash=src_turn.original_content_hash,
                    qdrant_point_id=new_turn_id,
                    is_active_branch=True,
                )
            )
            for link in src_turn.topic_links or []:
                mapped_topic_id = topic_id_map.get(link.topic_id)
                if mapped_topic_id is not None:
                    cloned_links.append(
                        MemoryTurnTopic(
                            turn_id=new_turn_id,
                            topic_id=mapped_topic_id,
                            is_primary=link.is_primary,
                        )
                    )

        self.db.add_all(cloned_turns)
        await self.db.flush()
        self.db.add_all(cloned_links)
        await self.db.flush()
        return cloned_topics, cloned_turns

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    async def _fetch_messages_by_ids(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        message_ids: Sequence[UUID],
    ) -> dict[UUID, Message]:
        if not message_ids:
            return {}
        unique_ids = list(dict.fromkeys(message_ids))
        stmt = select(Message).where(
            Message.owner_user_id == owner_user_id,
            Message.conversation_id == conversation_id,
            Message.id.in_(unique_ids),
        )
        rows = (await self.db.execute(stmt)).scalars().all()
        return {m.id: m for m in rows}

    @staticmethod
    def _resolve_active_branch_messages(
        all_messages: list[Message],
        active_leaf_id: UUID | None,
    ) -> list[Message]:
        """Walk parent pointers from `active_leaf_id` to root; fall back to chronological order if unset."""
        if not all_messages:
            return []
        if active_leaf_id is None:
            return all_messages

        by_id = {m.id: m for m in all_messages}
        if active_leaf_id not in by_id:
            return all_messages

        path: list[Message] = []
        visited: set[UUID] = set()
        curr: Message | None = by_id[active_leaf_id]
        while curr is not None and curr.id not in visited:
            visited.add(curr.id)
            path.append(curr)
            curr = by_id.get(curr.parent_message_id) if curr.parent_message_id else None
        path.reverse()
        return path

    @staticmethod
    def _short_preview(user_query: str, assistant_answer: str) -> str:
        q = " ".join(user_query.split())[:100]
        a = " ".join(assistant_answer.split())[:120]
        return f"User: {q} | Assistant: {a}".strip()


__all__ = [
    "OptimisticLockError",
    "UncompactedTurnRecord",
    "CompactedTurnInsert",
    "PersonalMemoryRepository",
]
