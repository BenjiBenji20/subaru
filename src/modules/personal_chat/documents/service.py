from datetime import datetime, timezone
import difflib
import hashlib
from typing import Any
from uuid import UUID, uuid4

from fastapi import Depends
from fastapi.params import Depends as DependsParam
from loguru import logger
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import NoInspectionAvailable

from core.settings import settings
from database.s3_service import S3StorageService
from exceptions.app_exception import (
    BadRequestException,
    ConflictException,
    NotFoundException,
)
from modules.personal_chat.documents.exporter import (
    ExportFormat,
    WorkspaceDocumentExporter,
    build_export_filename,
)
from modules.personal_chat.documents.model import (
    DocAuthorType,
    DocContentFormat,
    DocumentRevision,
    WorkspaceDocStatus,
    WorkspaceDocType,
    WorkspaceDocument,
)
from modules.personal_chat.documents.repository import WorkspaceDocumentRepository
from modules.personal_chat.documents.schema import (
    CreateDocumentRevisionRequest,
    CreateWorkspaceDocumentRequest,
    DeleteWorkspaceDocumentResponse,
    DocumentDiffResponse,
    DocumentRevisionDetailResponse,
    DocumentRevisionListResponse,
    DocumentRevisionResponse,
    PublishToRAGResponse,
    RollbackDocumentRequest,
    UpdateWorkspaceDocumentRequest,
    WorkspaceDocumentDetailResponse,
    WorkspaceDocumentListResponse,
    WorkspaceDocumentSummaryResponse,
)
from modules.rag.ingestion_pipeline.schema import ConfirmUploadRequest
from utils.schema_response import SchemaResponseDetails


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _safe_rel(obj: Any, attr: str, default: Any = None) -> Any:
    try:
        state = sa_inspect(obj)
        if attr in state.unloaded:
            return default
    except NoInspectionAvailable:
        pass
    return getattr(obj, attr, default)


def _revision_to_response(rev: DocumentRevision) -> DocumentRevisionResponse:
    return DocumentRevisionResponse(
        id=rev.id,
        document_id=rev.document_id,
        version_number=rev.version_number,
        author_type=rev.author_type,
        author_user_id=rev.author_user_id,
        source_message_id=rev.source_message_id,
        change_summary=rev.change_summary,
        content_text=rev.content_text,
        content_hash=rev.content_hash,
        created_at=rev.created_at,
    )


def _doc_to_summary(doc: WorkspaceDocument) -> WorkspaceDocumentSummaryResponse:
    return WorkspaceDocumentSummaryResponse(
        id=doc.id,
        owner_user_id=doc.owner_user_id,
        folder_id=doc.folder_id,
        conversation_id=doc.conversation_id,
        published_ingestion_document_id=doc.published_ingestion_document_id,
        title=doc.title,
        doc_type=doc.doc_type,
        content_format=doc.content_format,
        status=doc.status,
        visibility=doc.visibility,
        current_version=doc.current_version,
        current_revision_id=doc.current_revision_id,
        is_locked=doc.locked_by_run_id is not None,
        locked_by_run_id=doc.locked_by_run_id,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def get_workspace_document_exporter() -> WorkspaceDocumentExporter:
    """FastAPI DI provider for WorkspaceDocumentExporter."""
    return WorkspaceDocumentExporter()


def get_s3_storage_service() -> S3StorageService:
    """FastAPI DI provider for S3StorageService."""
    return S3StorageService()


class WorkspaceDocumentService:
    """Business logic for co-authored office documents, immutable versioning, export & RAG publish."""

    def __init__(
        self,
        repo: WorkspaceDocumentRepository = Depends(),
        exporter: WorkspaceDocumentExporter = Depends(get_workspace_document_exporter),
        s3_service: S3StorageService = Depends(get_s3_storage_service),
    ) -> None:
        self.repo = repo
        self.exporter = (
            WorkspaceDocumentExporter()
            if isinstance(exporter, DependsParam)
            else exporter
        )
        self.s3_service = (
            S3StorageService()
            if isinstance(s3_service, DependsParam)
            else s3_service
        )

    @staticmethod
    def _assert_not_locked(doc: WorkspaceDocument) -> None:
        if doc.locked_by_run_id is not None:
            raise ConflictException(
                message="Document is currently locked by an active AI agent run. Please wait until the edit completes.",
                error_code="DOCUMENT_LOCKED_BY_AGENT",
            )

    async def _require_owned_doc(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        include_current_revision: bool = True,
    ) -> WorkspaceDocument:
        doc = await self.repo.get_document_by_id(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=include_current_revision,
        )
        if doc is None:
            raise NotFoundException(
                message="Workspace document not found.",
                error_code="WORKSPACE_DOCUMENT_NOT_FOUND",
            )
        return doc

    async def _validate_links(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID | None,
        conversation_id: UUID | None,
    ) -> None:
        if folder_id is not None:
            folder = await self.repo.get_owned_folder(
                owner_user_id=owner_user_id,
                folder_id=folder_id,
            )
            if folder is None:
                raise NotFoundException(
                    message="Referenced folder not found.",
                    error_code="FOLDER_NOT_FOUND",
                )
        if conversation_id is not None:
            conv = await self.repo.get_owned_conversation(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            if conv is None:
                raise NotFoundException(
                    message="Referenced conversation not found.",
                    error_code="CONVERSATION_NOT_FOUND",
                )

    # ------------------------------------------------------------------
    # Document CRUD
    # ------------------------------------------------------------------

    async def create_document(
        self,
        *,
        owner_user_id: UUID,
        payload: CreateWorkspaceDocumentRequest,
        author_type: DocAuthorType = DocAuthorType.USER,
    ) -> WorkspaceDocumentDetailResponse:
        await self._validate_links(
            owner_user_id=owner_user_id,
            folder_id=payload.folder_id,
            conversation_id=payload.conversation_id,
        )

        initial_text = payload.initial_content or ""
        content_hash = _sha256_text(initial_text)
        try:
            doc = await self.repo.create_document(
                owner_user_id=owner_user_id,
                title=payload.title,
                doc_type=payload.doc_type,
                content_format=payload.content_format,
                folder_id=payload.folder_id,
                conversation_id=payload.conversation_id,
            )
            rev = await self.repo.create_revision(
                document=doc,
                version_number=1,
                author_type=author_type,
                author_user_id=(
                    owner_user_id if author_type == DocAuthorType.USER else None
                ),
                source_message_id=None,
                change_summary=payload.change_summary or "Initial version",
                content_text=initial_text,
                content_hash=content_hash,
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        return WorkspaceDocumentDetailResponse(
            document=_doc_to_summary(doc),
            current_revision=_revision_to_response(rev),
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document created successfully.",
                count=1,
            ),
        )

    async def list_documents(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID | None = None,
        conversation_id: UUID | None = None,
        status: WorkspaceDocStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> WorkspaceDocumentListResponse:
        rows = await self.repo.list_documents(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            conversation_id=conversation_id,
            status=status,
            limit=limit,
            offset=offset,
        )
        items = [_doc_to_summary(r) for r in rows]
        return WorkspaceDocumentListResponse(
            documents=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace documents retrieved successfully.",
                count=len(items),
            ),
        )

    async def get_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> WorkspaceDocumentDetailResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        curr_rev = _safe_rel(doc, "current_revision")
        if curr_rev is None and doc.current_version >= 1:
            curr_rev = await self.repo.get_revision_by_version(
                document_id=doc.id,
                version_number=doc.current_version,
            )
        return WorkspaceDocumentDetailResponse(
            document=_doc_to_summary(doc),
            current_revision=(
                _revision_to_response(curr_rev) if curr_rev is not None else None
            ),
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document retrieved successfully.",
                count=1,
            ),
        )

    async def update_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: UpdateWorkspaceDocumentRequest,
    ) -> WorkspaceDocumentDetailResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        self._assert_not_locked(doc)

        updates = payload.model_dump(exclude_unset=True)
        if "folder_id" in updates and updates["folder_id"] is not None:
            await self._validate_links(
                owner_user_id=owner_user_id,
                folder_id=updates["folder_id"],
                conversation_id=None,
            )

        if updates:
            try:
                doc = await self.repo.update_document(doc, updates)
                await self.repo.db.commit()
            except Exception:
                await self.repo.db.rollback()
                raise

        curr_rev = _safe_rel(doc, "current_revision")
        return WorkspaceDocumentDetailResponse(
            document=_doc_to_summary(doc),
            current_revision=(
                _revision_to_response(curr_rev) if curr_rev is not None else None
            ),
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document updated successfully.",
                count=1,
            ),
        )

    async def delete_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> DeleteWorkspaceDocumentResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        self._assert_not_locked(doc)

        try:
            await self.repo.delete_document(doc)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        return DeleteWorkspaceDocumentResponse(
            deleted=True,
            document_id=document_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document deleted successfully.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Immutable Revisions, Deduplication, Diff & Rollback
    # ------------------------------------------------------------------

    async def create_revision(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: CreateDocumentRevisionRequest,
        author_type: DocAuthorType = DocAuthorType.USER,
        agent_run_id: UUID | None = None,
    ) -> DocumentRevisionDetailResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        if author_type == DocAuthorType.USER:
            self._assert_not_locked(doc)
        elif (
            doc.locked_by_run_id is not None
            and agent_run_id is not None
            and doc.locked_by_run_id != agent_run_id
        ):
            raise ConflictException(
                message="Document is locked by a different active agent run.",
                error_code="DOCUMENT_LOCKED_BY_AGENT",
            )

        curr_rev = _safe_rel(doc, "current_revision")
        if curr_rev is None and doc.current_version >= 1:
            curr_rev = await self.repo.get_revision_by_version(
                document_id=doc.id,
                version_number=doc.current_version,
            )

        new_hash = _sha256_text(payload.content_text)
        if curr_rev is not None and curr_rev.content_hash == new_hash:
            return DocumentRevisionDetailResponse(
                revision=_revision_to_response(curr_rev),
                deduplicated=True,
                response_details=SchemaResponseDetails(
                    status=True,
                    description="No content changes detected; kept current revision.",
                    count=1,
                ),
            )

        next_version = (curr_rev.version_number if curr_rev is not None else 0) + 1
        lock_acquired = False
        try:
            if author_type == DocAuthorType.AGENT and agent_run_id is not None:
                await self.repo.update_document(doc, {"locked_by_run_id": agent_run_id})
                lock_acquired = True

            rev = await self.repo.create_revision(
                document=doc,
                version_number=next_version,
                author_type=author_type,
                author_user_id=(
                    owner_user_id if author_type == DocAuthorType.USER else None
                ),
                source_message_id=payload.source_message_id,
                change_summary=payload.change_summary,
                content_text=payload.content_text,
                content_hash=new_hash,
            )
            if lock_acquired:
                await self.repo.update_document(doc, {"locked_by_run_id": None})
                lock_acquired = False
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise
        finally:
            if lock_acquired:
                try:
                    await self.repo.update_document(doc, {"locked_by_run_id": None})
                    await self.repo.db.commit()
                except Exception:
                    await self.repo.db.rollback()
                    logger.warning(
                        "Failed to release agent lock on workspace document {}.",
                        document_id,
                    )

        return DocumentRevisionDetailResponse(
            revision=_revision_to_response(rev),
            deduplicated=False,
            response_details=SchemaResponseDetails(
                status=True,
                description=f"Created revision v{rev.version_number} successfully.",
                count=1,
            ),
        )

    async def list_revisions(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> DocumentRevisionListResponse:
        await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        rows = await self.repo.list_revisions(
            document_id=document_id,
            limit=limit,
            offset=offset,
        )
        items = [_revision_to_response(r) for r in rows]
        return DocumentRevisionListResponse(
            document_id=document_id,
            revisions=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Document revisions retrieved successfully.",
                count=len(items),
            ),
        )

    async def get_revision(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        version_number: int,
    ) -> DocumentRevisionDetailResponse:
        await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        rev = await self.repo.get_revision_by_version(
            document_id=document_id,
            version_number=version_number,
        )
        if rev is None:
            raise NotFoundException(
                message=f"Revision v{version_number} not found for this document.",
                error_code="DOCUMENT_REVISION_NOT_FOUND",
            )
        return DocumentRevisionDetailResponse(
            revision=_revision_to_response(rev),
            deduplicated=False,
            response_details=SchemaResponseDetails(
                status=True,
                description="Document revision retrieved successfully.",
                count=1,
            ),
        )

    async def get_diff(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        from_version: int,
        to_version: int,
    ) -> DocumentDiffResponse:
        await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        from_rev = await self.repo.get_revision_by_version(
            document_id=document_id,
            version_number=from_version,
        )
        if from_rev is None:
            raise NotFoundException(
                message=f"Source revision v{from_version} not found.",
                error_code="DOCUMENT_REVISION_NOT_FOUND",
            )
        to_rev = await self.repo.get_revision_by_version(
            document_id=document_id,
            version_number=to_version,
        )
        if to_rev is None:
            raise NotFoundException(
                message=f"Target revision v{to_version} not found.",
                error_code="DOCUMENT_REVISION_NOT_FOUND",
            )

        from_lines = (from_rev.content_text or "").splitlines(keepends=True)
        to_lines = (to_rev.content_text or "").splitlines(keepends=True)
        diff_lines = list(
            difflib.unified_diff(
                from_lines,
                to_lines,
                fromfile=f"v{from_version}",
                tofile=f"v{to_version}",
            )
        )
        added = sum(
            1
            for line in diff_lines
            if line.startswith("+") and not line.startswith("+++")
        )
        removed = sum(
            1
            for line in diff_lines
            if line.startswith("-") and not line.startswith("---")
        )
        unified = "".join(diff_lines)
        return DocumentDiffResponse(
            document_id=document_id,
            from_version=from_version,
            to_version=to_version,
            unified_diff=unified,
            added_lines=added,
            removed_lines=removed,
            changed=bool(unified),
            response_details=SchemaResponseDetails(
                status=True,
                description="Document revision diff computed successfully.",
                count=1,
            ),
        )

    async def rollback_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: RollbackDocumentRequest,
    ) -> DocumentRevisionDetailResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        self._assert_not_locked(doc)

        target_rev = await self.repo.get_revision_by_version(
            document_id=document_id,
            version_number=payload.target_version,
        )
        if target_rev is None:
            raise NotFoundException(
                message=f"Target revision v{payload.target_version} not found.",
                error_code="DOCUMENT_REVISION_NOT_FOUND",
            )

        summary = payload.change_summary or f"Rolled back to v{payload.target_version}"
        return await self.create_revision(
            owner_user_id=owner_user_id,
            document_id=document_id,
            payload=CreateDocumentRevisionRequest(
                content_text=target_rev.content_text,
                change_summary=summary,
            ),
            author_type=DocAuthorType.USER,
        )

    # ------------------------------------------------------------------
    # Stateless On-Demand Export (.md, .docx, .pdf)
    # ------------------------------------------------------------------

    async def export_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        fmt: ExportFormat,
        version: int | None = None,
    ) -> tuple[bytes, str, str]:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        if version is not None:
            rev = await self.repo.get_revision_by_version(
                document_id=document_id,
                version_number=version,
            )
            if rev is None:
                raise NotFoundException(
                    message=f"Revision v{version} not found for export.",
                    error_code="DOCUMENT_REVISION_NOT_FOUND",
                )
        else:
            rev = _safe_rel(doc, "current_revision")
            if rev is None:
                rev = await self.repo.get_revision_by_version(
                    document_id=document_id,
                    version_number=doc.current_version,
                )

        content_text = rev.content_text if rev is not None else ""
        ver_num = rev.version_number if rev is not None else doc.current_version
        return await self.exporter.export(
            title=doc.title,
            content_text=content_text,
            fmt=fmt,
            version=ver_num,
        )

    # ------------------------------------------------------------------
    # Publish Finalized Document to RAG Ingestion Pipeline
    # ------------------------------------------------------------------

    async def publish_to_rag(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        ingestion_service: Any,
    ) -> tuple[PublishToRAGResponse, list[Any]]:
        """Finalize document, upload Markdown bytes to S3, and confirm via IngestionPipelineService."""
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        self._assert_not_locked(doc)

        rev = _safe_rel(doc, "current_revision")
        if rev is None:
            rev = await self.repo.get_revision_by_version(
                document_id=document_id,
                version_number=doc.current_version,
            )
        content_text = (rev.content_text if rev is not None else "").strip()
        if not content_text:
            raise BadRequestException(
                message="Cannot publish an empty workspace document to RAG.",
                error_code="WORKSPACE_DOCUMENT_EMPTY",
            )

        ver_num = rev.version_number if rev is not None else doc.current_version
        filename = build_export_filename(doc.title, "md", version=ver_num)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        storage_key = (
            f"workspace_published/{owner_user_id}/{doc.id}_v{ver_num}_{ts}_{uuid4().hex[:8]}.md"
        )
        source_uri = await self.s3_service.upload_bytes(
            object_key=storage_key,
            data=content_text.encode("utf-8"),
            content_type="text/markdown",
        )

        confirmed = await ingestion_service.bulk_confirm_uploads(
            uploads=[
                ConfirmUploadRequest(
                    source=source_uri,
                    filename=filename,
                    file_type="md",
                    mime_type="text/markdown",
                    storage_key=storage_key,
                )
            ],
            user_id=owner_user_id,
        )
        if not confirmed:
            raise BadRequestException(
                message="Failed to register published document in RAG ingestion pipeline.",
                error_code="RAG_PUBLISH_CONFIRM_FAILED",
            )

        ingested_doc = confirmed[0]
        try:
            doc = await self.repo.update_document(
                doc,
                {
                    "status": WorkspaceDocStatus.FINALIZED,
                    "published_ingestion_document_id": ingested_doc.id,
                },
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        response = PublishToRAGResponse(
            document=_doc_to_summary(doc),
            ingestion_document_id=ingested_doc.id,
            ingestion_status=str(
                getattr(ingested_doc, "ingestion_status", "pending")
            ),
            storage_key=storage_key,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document finalized and queued for RAG ingestion.",
                count=1,
            ),
        )
        return response, list(confirmed)


__all__ = [
    "WorkspaceDocumentService",
    "get_s3_storage_service",
    "get_workspace_document_exporter",
]
