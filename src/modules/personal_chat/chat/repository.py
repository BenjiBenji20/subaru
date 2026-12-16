from typing import Sequence
from uuid import UUID

from fastapi import Depends
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from database.db_session import get_async_db
from modules.personal_chat.chat.model import (
    Conversation,
    ConversationDocument,
    Folder,
)
from modules.rag.ingestion_pipeline.model import Document


class ChatRepository:
    """Async SQLAlchemy 2.0 flush-only repository for personal chat conversations & pinned docs."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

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
