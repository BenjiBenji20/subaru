from datetime import datetime
from typing import Sequence
from uuid import UUID

from fastapi import Depends
from sqlalchemy import delete, nulls_last, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from base.postgres_base import generate_uuid
from database.db_session import get_async_db
from modules.personal_chat.chat.model import (
    Conversation,
    ConversationDocument,
    ConversationStatus,
    Folder,
    Message,
    MessageCitation,
    MessageRole,
)
from modules.rag.ingestion_pipeline.model import Document


class ChatRepository:
    """Async SQLAlchemy 2.0 flush-only repository for personal chat conversations, branching & pins."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Conversation CRUD & Folder Ownership
    # ------------------------------------------------------------------

    async def get_owned_folder(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
    ) -> Folder | None:
        stmt = (
            select(Folder)
            .where(
                Folder.id == folder_id,
                Folder.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_conversation_by_id(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> Conversation | None:
        stmt = (
            select(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def list_conversations(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID | None = None,
        status: ConversationStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Conversation]:
        stmt = select(Conversation).where(
            Conversation.owner_user_id == owner_user_id
        )
        if folder_id is not None:
            stmt = stmt.where(Conversation.folder_id == folder_id)
        if status is not None:
            stmt = stmt.where(Conversation.status == status)
        else:
            # Exclude archived conversations by default unless explicitly requested
            stmt = stmt.where(Conversation.status != ConversationStatus.ARCHIVED)

        stmt = (
            stmt.order_by(
                nulls_last(Conversation.last_message_at.desc()),
                Conversation.created_at.desc(),
            )
            .limit(limit)
            .offset(offset)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def create_conversation(
        self,
        *,
        owner_user_id: UUID,
        title: str = "New Chat",
        folder_id: UUID | None = None,
        custom_instructions: str | None = None,
        model_override: str | None = None,
    ) -> Conversation:
        conversation = Conversation(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            title=title,
            custom_instructions=custom_instructions,
            model_override=model_override,
        )
        self.db.add(conversation)
        await self.db.flush()
        return conversation

    async def update_conversation(
        self,
        conversation: Conversation,
        updates: dict,
    ) -> Conversation:
        for field_name, value in updates.items():
            if hasattr(conversation, field_name):
                setattr(conversation, field_name, value)
        self.db.add(conversation)
        await self.db.flush()
        return conversation

    async def delete_conversation(self, conversation: Conversation) -> None:
        await self.db.delete(conversation)
        await self.db.flush()

    # ------------------------------------------------------------------
    # Message Tree, Citations & Copy-on-Fork
    # ------------------------------------------------------------------

    async def list_conversation_messages_with_citations(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> list[Message]:
        """Fetch all messages in a conversation with eager-loaded citations & asset metadata (zero N+1)."""
        stmt = (
            select(Message)
            .options(
                selectinload(Message.citations).selectinload(MessageCitation.document),
                selectinload(Message.citations).selectinload(MessageCitation.chunk_asset),
                selectinload(Message.citations).selectinload(MessageCitation.tabular_table),
            )
            .where(
                Message.owner_user_id == owner_user_id,
                Message.conversation_id == conversation_id,
            )
            .order_by(Message.created_at.asc(), Message.id.asc())
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def copy_on_fork(
        self,
        *,
        owner_user_id: UUID,
        source_conversation: Conversation,
        source_message_id: UUID,
        linear_messages: Sequence[Message],
        title: str,
        folder_id: UUID | None,
        copy_pinned_documents: bool = True,
    ) -> tuple[Conversation, dict[UUID, UUID]]:
        """Atomically clone `linear_messages` + citations (+ optional pins) into a new Conversation.

        Flush-only: caller owns `commit()` / `rollback()`.
        Returns `(forked_conversation, copied_message_id_map)`.
        """
        fork_conv_id = generate_uuid()
        forked = Conversation(
            id=fork_conv_id,
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            title=title[:255],
            custom_instructions=source_conversation.custom_instructions,
            model_override=source_conversation.model_override,
            visibility=source_conversation.visibility,
            status=ConversationStatus.ACTIVE,
            forked_from_conversation_id=source_conversation.id,
            forked_from_message_id=source_message_id,
            turn_count=0,
            last_message_at=None,
        )
        self.db.add(forked)
        await self.db.flush()

        copied_msg_id_map: dict[UUID, UUID] = {}
        new_messages: list[Message] = []
        new_citations: list[MessageCitation] = []
        last_created_at: datetime | None = None
        assistant_turns = 0

        for src_msg in linear_messages:
            new_msg_id = generate_uuid()
            copied_msg_id_map[src_msg.id] = new_msg_id
            mapped_parent = (
                copied_msg_id_map.get(src_msg.parent_message_id)
                if src_msg.parent_message_id is not None
                else None
            )
            if src_msg.role == MessageRole.ASSISTANT:
                assistant_turns += 1
            if src_msg.created_at is not None:
                last_created_at = src_msg.created_at

            new_messages.append(
                Message(
                    id=new_msg_id,
                    conversation_id=fork_conv_id,
                    owner_user_id=owner_user_id,
                    parent_message_id=mapped_parent,
                    turn_index=src_msg.turn_index,
                    role=src_msg.role,
                    content=src_msg.content,
                    status=src_msg.status,
                    model_name=src_msg.model_name,
                    token_count=src_msg.token_count,
                    metadata_json=dict(src_msg.metadata_json or {}),
                )
            )
            for cit in src_msg.citations or []:
                new_citations.append(
                    MessageCitation(
                        id=generate_uuid(),
                        message_id=new_msg_id,
                        document_id=cit.document_id,
                        chunk_asset_id=cit.chunk_asset_id,
                        tabular_table_id=cit.tabular_table_id,
                        qdrant_chunk_id=cit.qdrant_chunk_id,
                        citation_index=cit.citation_index,
                        citation_type=cit.citation_type,
                        page_number=cit.page_number,
                        relevance_score=cit.relevance_score,
                        excerpt=cit.excerpt,
                    )
                )

        if new_messages:
            self.db.add_all(new_messages)
            await self.db.flush()
        if new_citations:
            self.db.add_all(new_citations)
            await self.db.flush()

        if copy_pinned_documents:
            src_pins = await self.list_conversation_pins(
                conversation_id=source_conversation.id
            )
            cloned_pins = [
                ConversationDocument(
                    conversation_id=fork_conv_id,
                    document_id=pin.document_id,
                    pinned_by_user_id=owner_user_id,
                )
                for pin in src_pins
            ]
            if cloned_pins:
                self.db.add_all(cloned_pins)
                await self.db.flush()

        forked.active_leaf_message_id = copied_msg_id_map.get(source_message_id)
        forked.turn_count = assistant_turns
        forked.last_message_at = last_created_at
        self.db.add(forked)
        await self.db.flush()

        return forked, copied_msg_id_map

    # ------------------------------------------------------------------
    # Effective Context & Pinned RAG Documents
    # ------------------------------------------------------------------

    async def get_conversation_with_effective_context(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> Conversation | None:
        """Eager-load conversation, parent folder, and both pin sets in one round-trip (zero N+1)."""
        stmt = (
            select(Conversation)
            .options(
                selectinload(Conversation.folder).selectinload(Folder.pinned_documents),
                selectinload(Conversation.pinned_documents),
            )
            .where(
                Conversation.id == conversation_id,
                Conversation.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_owned_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> Document | None:
        """Strictly verify document existence and ownership in `ingestion.documents`."""
        stmt = (
            select(Document)
            .where(
                Document.id == document_id,
                Document.user_id == owner_user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_conversation_pin(
        self,
        *,
        conversation_id: UUID,
        document_id: UUID,
    ) -> ConversationDocument | None:
        stmt = (
            select(ConversationDocument)
            .where(
                ConversationDocument.conversation_id == conversation_id,
                ConversationDocument.document_id == document_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def list_conversation_pins(
        self,
        *,
        conversation_id: UUID,
    ) -> Sequence[ConversationDocument]:
        stmt = (
            select(ConversationDocument)
            .options(selectinload(ConversationDocument.document))
            .where(ConversationDocument.conversation_id == conversation_id)
            .order_by(ConversationDocument.created_at.desc())
        )
        result = await self.db.execute(stmt)
        return result.scalars().all()

    async def pin_document_to_conversation(
        self,
        *,
        conversation_id: UUID,
        document_id: UUID,
        pinned_by_user_id: UUID,
    ) -> ConversationDocument:
        pin = ConversationDocument(
            conversation_id=conversation_id,
            document_id=document_id,
            pinned_by_user_id=pinned_by_user_id,
        )
        self.db.add(pin)
        await self.db.flush()
        return pin

    async def unpin_document_from_conversation(
        self,
        *,
        conversation_id: UUID,
        document_id: UUID,
    ) -> bool:
        stmt = (
            delete(ConversationDocument)
            .where(
                ConversationDocument.conversation_id == conversation_id,
                ConversationDocument.document_id == document_id,
            )
            .returning(ConversationDocument.document_id)
        )
        deleted_id = (await self.db.execute(stmt)).scalar_one_or_none()
        await self.db.flush()
        return deleted_id is not None
