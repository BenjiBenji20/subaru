from typing import Sequence
from uuid import UUID

from fastapi import Depends
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from database.db_session import get_async_db
from modules.personal_chat.folders.model import Folder, FolderDocument
from modules.rag.ingestion_pipeline.model import Document


class FolderRepository:
    """Async SQLAlchemy 2.0 flush-only repository for personal chat folders & folder pins."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Folder Queries & Flush-Only Mutations
    # ------------------------------------------------------------------

    async def get_folder_by_id(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
        include_pinned_documents: bool = False,
    ) -> Folder | None:
        stmt = select(Folder).where(
            Folder.id == folder_id,
            Folder.owner_user_id == owner_user_id,
        )
        if include_pinned_documents:
            stmt = stmt.options(
                selectinload(Folder.pinned_documents).selectinload(
                    FolderDocument.document
                )
            )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_folder_by_name(
        self,
        *,
        owner_user_id: UUID,
        name: str,
    ) -> Folder | None:
        stmt = (
            select(Folder)
            .where(
                Folder.owner_user_id == owner_user_id,
                Folder.name == name,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def list_folders(
        self,
        *,
        owner_user_id: UUID,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Folder]:
        stmt = (
            select(Folder)
            .options(selectinload(Folder.pinned_documents))
            .where(Folder.owner_user_id == owner_user_id)
        )
        if not include_archived:
            stmt = stmt.where(Folder.is_archived.is_(False))
        stmt = stmt.order_by(Folder.updated_at.desc()).limit(limit).offset(offset)
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def create_folder(
        self,
        *,
        owner_user_id: UUID,
        name: str,
        description: str | None = None,
        custom_instructions: str | None = None,
        default_model: str | None = None,
    ) -> Folder:
        folder = Folder(
            owner_user_id=owner_user_id,
            name=name,
            description=description,
            custom_instructions=custom_instructions,
            default_model=default_model,
        )
        self.db.add(folder)
        await self.db.flush()
        return folder

    async def update_folder(
        self,
        folder: Folder,
        updates: dict,
    ) -> Folder:
        for field_name, value in updates.items():
            if hasattr(folder, field_name):
                setattr(folder, field_name, value)
        self.db.add(folder)
        await self.db.flush()
        return folder

    async def delete_folder(self, folder: Folder) -> None:
        await self.db.delete(folder)
        await self.db.flush()

    # ------------------------------------------------------------------
    # Document Ownership & Folder Pinning
    # ------------------------------------------------------------------

    async def get_owned_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> Document | None:
        """Strictly verify that `document_id` exists in `ingestion.documents` and belongs to `owner_user_id`."""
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

    async def get_folder_pin(
        self,
        *,
        folder_id: UUID,
        document_id: UUID,
    ) -> FolderDocument | None:
        stmt = (
            select(FolderDocument)
            .where(
                FolderDocument.folder_id == folder_id,
                FolderDocument.document_id == document_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def list_folder_pins(
        self,
        *,
        folder_id: UUID,
    ) -> Sequence[FolderDocument]:
        stmt = (
            select(FolderDocument)
            .options(selectinload(FolderDocument.document))
            .where(FolderDocument.folder_id == folder_id)
            .order_by(FolderDocument.created_at.desc())
        )
        result = await self.db.execute(stmt)
        return result.scalars().all()

    async def pin_document_to_folder(
        self,
        *,
        folder_id: UUID,
        document_id: UUID,
        pinned_by_user_id: UUID,
    ) -> FolderDocument:
        pin = FolderDocument(
            folder_id=folder_id,
            document_id=document_id,
            pinned_by_user_id=pinned_by_user_id,
        )
        self.db.add(pin)
        await self.db.flush()
        return pin

    async def unpin_document_from_folder(
        self,
        *,
        folder_id: UUID,
        document_id: UUID,
    ) -> bool:
        stmt = (
            delete(FolderDocument)
            .where(
                FolderDocument.folder_id == folder_id,
                FolderDocument.document_id == document_id,
            )
            .returning(FolderDocument.document_id)
        )
        deleted_id = (await self.db.execute(stmt)).scalar_one_or_none()
        await self.db.flush()
        return deleted_id is not None
