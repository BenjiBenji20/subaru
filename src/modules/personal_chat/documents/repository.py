from typing import Any
from uuid import UUID

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from database.db_session import get_async_db
from modules.personal_chat.chat.model import Conversation, Folder
from modules.personal_chat.documents.model import (
    DocAuthorType,
    DocContentFormat,
    DocumentRevision,
    WorkspaceDocStatus,
    WorkspaceDocType,
    WorkspaceDocument,
)


class WorkspaceDocumentRepository:
    """Async SQLAlchemy 2.0 flush-only repository for co-authored workspace documents."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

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
        return (await self.db.execute(stmt)).scalars().first()

    async def get_owned_conversation(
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
        return (await self.db.execute(stmt)).scalars().first()

    async def create_document(
        self,
        *,
        owner_user_id: UUID,
        title: str,
        doc_type: WorkspaceDocType,
        content_format: DocContentFormat,
        folder_id: UUID | None = None,
        conversation_id: UUID | None = None,
    ) -> WorkspaceDocument:
        doc = WorkspaceDocument(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            conversation_id=conversation_id,
            title=title,
            doc_type=doc_type,
            content_format=content_format,
            status=WorkspaceDocStatus.DRAFT,
            current_version=1,
        )
        self.db.add(doc)
        await self.db.flush()
        return doc

    async def create_revision(
        self,
        *,
        document: WorkspaceDocument,
        version_number: int,
        author_type: DocAuthorType,
        author_user_id: UUID | None,
        source_message_id: UUID | None,
        change_summary: str | None,
        content_text: str,
        content_hash: str,
    ) -> DocumentRevision:
        rev = DocumentRevision(
            document_id=document.id,
            version_number=version_number,
            author_type=author_type,
            author_user_id=author_user_id,
            source_message_id=source_message_id,
            change_summary=change_summary,
            content_text=content_text,
            content_hash=content_hash,
        )
        self.db.add(rev)
        await self.db.flush()

        document.current_version = version_number
        document.current_revision_id = rev.id
        self.db.add(document)
        await self.db.flush()
        return rev

    async def get_document_by_id(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        include_current_revision: bool = True,
    ) -> WorkspaceDocument | None:
        stmt = select(WorkspaceDocument).where(
            WorkspaceDocument.id == document_id,
            WorkspaceDocument.owner_user_id == owner_user_id,
        )
        if include_current_revision:
            stmt = stmt.options(selectinload(WorkspaceDocument.current_revision))
        stmt = stmt.limit(1)
        return (await self.db.execute(stmt)).scalars().first()

    async def list_documents(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID | None = None,
        conversation_id: UUID | None = None,
        status: WorkspaceDocStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[WorkspaceDocument]:
        stmt = select(WorkspaceDocument).where(
            WorkspaceDocument.owner_user_id == owner_user_id
        )
        if folder_id is not None:
            stmt = stmt.where(WorkspaceDocument.folder_id == folder_id)
        if conversation_id is not None:
            stmt = stmt.where(WorkspaceDocument.conversation_id == conversation_id)
        if status is not None:
            stmt = stmt.where(WorkspaceDocument.status == status)
        stmt = (
            stmt.order_by(WorkspaceDocument.updated_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def update_document(
        self,
        document: WorkspaceDocument,
        updates: dict[str, Any],
    ) -> WorkspaceDocument:
        for field_name, value in updates.items():
            if hasattr(document, field_name):
                setattr(document, field_name, value)
        self.db.add(document)
        await self.db.flush()
        return document

    async def delete_document(self, document: WorkspaceDocument) -> None:
        await self.db.delete(document)
        await self.db.flush()

    async def list_revisions(
        self,
        *,
        document_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DocumentRevision]:
        stmt = (
            select(DocumentRevision)
            .where(DocumentRevision.document_id == document_id)
            .order_by(DocumentRevision.version_number.desc())
            .limit(limit)
            .offset(offset)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def get_revision_by_version(
        self,
        *,
        document_id: UUID,
        version_number: int,
    ) -> DocumentRevision | None:
        stmt = (
            select(DocumentRevision)
            .where(
                DocumentRevision.document_id == document_id,
                DocumentRevision.version_number == version_number,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()


__all__ = ["WorkspaceDocumentRepository"]
