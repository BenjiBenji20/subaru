from datetime import datetime, timezone
from uuid import UUID

from fastapi import Depends
from sqlalchemy.exc import IntegrityError

from exceptions.app_exception import ConflictException, NotFoundException
from modules.personal_chat.folders.model import Folder, FolderDocument
from modules.personal_chat.folders.repository import FolderRepository
from modules.personal_chat.folders.schema import (
    CreateFolderRequest,
    DeleteResourceResponse,
    FolderDetailResponse,
    FolderListResponse,
    FolderResponse,
    PinDocumentRequest,
    PinnedDocumentItem,
    PinnedDocumentListResponse,
    PinnedDocumentResponse,
    UpdateFolderRequest,
)
from modules.rag.ingestion_pipeline.model import Document
from utils.schema_response import SchemaResponseDetails


def _folder_to_response(folder: Folder, *, pinned_count: int | None = None) -> FolderResponse:
    count = (
        pinned_count
        if pinned_count is not None
        else len(getattr(folder, "pinned_documents", None) or [])
    )
    return FolderResponse(
        id=folder.id,
        owner_user_id=folder.owner_user_id,
        name=folder.name,
        description=folder.description,
        custom_instructions=folder.custom_instructions,
        default_model=folder.default_model,
        visibility=folder.visibility,
        is_archived=folder.is_archived,
        pinned_document_count=count,
        created_at=folder.created_at,
        updated_at=folder.updated_at,
    )


def _pin_to_item(
    pin: FolderDocument,
    doc: Document,
) -> PinnedDocumentItem:
    return PinnedDocumentItem(
        document_id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        mime_type=doc.mime_type,
        file_size_bytes=doc.file_size_bytes,
        status=doc.status,
        pinned_at=pin.created_at or datetime.now(timezone.utc),
    )


class FolderService:
    """Business logic, ownership enforcement, and transaction control for personal folders."""

    def __init__(self, repo: FolderRepository = Depends()) -> None:
        self.repo = repo

    async def create_folder(
        self,
        *,
        owner_user_id: UUID,
        payload: CreateFolderRequest,
    ) -> FolderDetailResponse:
        existing = await self.repo.get_folder_by_name(
            owner_user_id=owner_user_id,
            name=payload.name,
        )
        if existing is not None:
            raise ConflictException(
                message=f"A folder named '{payload.name}' already exists.",
                error_code="FOLDER_NAME_CONFLICT",
            )

        try:
            folder = await self.repo.create_folder(
                owner_user_id=owner_user_id,
                name=payload.name,
                description=payload.description,
                custom_instructions=payload.custom_instructions,
                default_model=payload.default_model,
            )
            await self.repo.db.commit()
            await self.repo.db.refresh(folder)
        except IntegrityError as exc:
            await self.repo.db.rollback()
            raise ConflictException(
                message=f"A folder named '{payload.name}' already exists.",
                error_code="FOLDER_NAME_CONFLICT",
            ) from exc
        except Exception:
            await self.repo.db.rollback()
            raise

        return FolderDetailResponse(
            folder=_folder_to_response(folder, pinned_count=0),
            pinned_documents=[],
            response_details=SchemaResponseDetails(
                status=True,
                description="Folder created successfully.",
                count=1,
            ),
        )

    async def list_folders(
        self,
        *,
        owner_user_id: UUID,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> FolderListResponse:
        rows = await self.repo.list_folders(
            owner_user_id=owner_user_id,
            include_archived=include_archived,
            limit=limit,
            offset=offset,
        )
        items = [_folder_to_response(row) for row in rows]
        return FolderListResponse(
            folders=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Folders retrieved successfully.",
                count=len(items),
            ),
        )

    async def get_folder(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
    ) -> FolderDetailResponse:
        folder = await self.repo.get_folder_by_id(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            include_pinned_documents=True,
        )
        if folder is None:
            raise NotFoundException(
                message="Folder not found.",
                error_code="FOLDER_NOT_FOUND",
            )

        pinned_items = [
            _pin_to_item(pin, pin.document)
            for pin in (folder.pinned_documents or [])
            if pin.document is not None
        ]
        return FolderDetailResponse(
            folder=_folder_to_response(folder, pinned_count=len(pinned_items)),
            pinned_documents=pinned_items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Folder retrieved successfully.",
                count=1,
            ),
        )

    async def update_folder(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
        payload: UpdateFolderRequest,
    ) -> FolderDetailResponse:
        folder = await self.repo.get_folder_by_id(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            include_pinned_documents=True,
        )
        if folder is None:
            raise NotFoundException(
                message="Folder not found.",
                error_code="FOLDER_NOT_FOUND",
            )

        updates = payload.model_dump(exclude_unset=True)
        if "name" in updates and updates["name"] is None:
            updates.pop("name")
        if "is_archived" in updates and updates["is_archived"] is None:
            updates.pop("is_archived")

        if "name" in updates and updates["name"] != folder.name:
            conflict = await self.repo.get_folder_by_name(
                owner_user_id=owner_user_id,
                name=updates["name"],
            )
            if conflict is not None and conflict.id != folder.id:
                raise ConflictException(
                    message=f"A folder named '{updates['name']}' already exists.",
                    error_code="FOLDER_NAME_CONFLICT",
                )

        if updates:
            try:
                folder = await self.repo.update_folder(folder, updates)
                await self.repo.db.commit()
                await self.repo.db.refresh(folder)
            except IntegrityError as exc:
                await self.repo.db.rollback()
                raise ConflictException(
                    message="Folder update conflicted with an existing folder name.",
                    error_code="FOLDER_NAME_CONFLICT",
                ) from exc
            except Exception:
                await self.repo.db.rollback()
                raise

        pinned_items = [
            _pin_to_item(pin, pin.document)
            for pin in (folder.pinned_documents or [])
            if pin.document is not None
        ]
        return FolderDetailResponse(
            folder=_folder_to_response(folder, pinned_count=len(pinned_items)),
            pinned_documents=pinned_items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Folder updated successfully.",
                count=1,
            ),
        )

    async def delete_folder(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
    ) -> DeleteResourceResponse:
        folder = await self.repo.get_folder_by_id(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        if folder is None:
            raise NotFoundException(
                message="Folder not found.",
                error_code="FOLDER_NOT_FOUND",
            )

        try:
            await self.repo.delete_folder(folder)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        return DeleteResourceResponse(
            deleted=True,
            resource_id=folder_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Folder deleted successfully.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Folder Pinned RAG Documents
    # ------------------------------------------------------------------

    async def pin_document(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
        payload: PinDocumentRequest,
    ) -> PinnedDocumentResponse:
        folder = await self.repo.get_folder_by_id(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        if folder is None:
            raise NotFoundException(
                message="Folder not found.",
                error_code="FOLDER_NOT_FOUND",
            )

        # Cross-tenant pinning guard: always verify document ownership in ingestion.documents
        doc = await self.repo.get_owned_document(
            owner_user_id=owner_user_id,
            document_id=payload.document_id,
        )
        if doc is None:
            raise NotFoundException(
                message="Document not found.",
                error_code="DOCUMENT_NOT_FOUND",
            )

        existing = await self.repo.get_folder_pin(
            folder_id=folder_id,
            document_id=payload.document_id,
        )
        if existing is not None:
            raise ConflictException(
                message="Document is already pinned to this folder.",
                error_code="DOCUMENT_ALREADY_PINNED",
            )

        try:
            pin = await self.repo.pin_document_to_folder(
                folder_id=folder_id,
                document_id=payload.document_id,
                pinned_by_user_id=owner_user_id,
            )
            await self.repo.db.commit()
        except IntegrityError as exc:
            await self.repo.db.rollback()
            raise ConflictException(
                message="Document is already pinned to this folder.",
                error_code="DOCUMENT_ALREADY_PINNED",
            ) from exc
        except Exception:
            await self.repo.db.rollback()
            raise

        return PinnedDocumentResponse(
            pinned_document=_pin_to_item(pin, doc),
            response_details=SchemaResponseDetails(
                status=True,
                description="Document pinned to folder successfully.",
                count=1,
            ),
        )

    async def list_pinned_documents(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
    ) -> PinnedDocumentListResponse:
        folder = await self.repo.get_folder_by_id(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        if folder is None:
            raise NotFoundException(
                message="Folder not found.",
                error_code="FOLDER_NOT_FOUND",
            )

        pins = await self.repo.list_folder_pins(folder_id=folder_id)
        items = [
            _pin_to_item(pin, pin.document)
            for pin in pins
            if pin.document is not None
        ]
        return PinnedDocumentListResponse(
            pinned_documents=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Folder pinned documents retrieved successfully.",
                count=len(items),
            ),
        )

    async def unpin_document(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
        document_id: UUID,
    ) -> DeleteResourceResponse:
        folder = await self.repo.get_folder_by_id(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        if folder is None:
            raise NotFoundException(
                message="Folder not found.",
                error_code="FOLDER_NOT_FOUND",
            )

        try:
            removed = await self.repo.unpin_document_from_folder(
                folder_id=folder_id,
                document_id=document_id,
            )
            if not removed:
                raise NotFoundException(
                    message="Pinned document not found in this folder.",
                    error_code="PINNED_DOCUMENT_NOT_FOUND",
                )
            await self.repo.db.commit()
        except NotFoundException:
            await self.repo.db.rollback()
            raise
        except Exception:
            await self.repo.db.rollback()
            raise

        return DeleteResourceResponse(
            deleted=True,
            resource_id=document_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Document unpinned from folder successfully.",
                count=1,
            ),
        )
