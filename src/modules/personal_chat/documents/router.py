from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Response, status
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.personal_chat.documents.model import WorkspaceDocStatus
from modules.personal_chat.documents.schema import (
    CreateDocumentRevisionRequest,
    CreateWorkspaceDocumentRequest,
    DeleteWorkspaceDocumentResponse,
    DocumentDiffResponse,
    DocumentRevisionDetailResponse,
    DocumentRevisionListResponse,
    ExportFormat,
    PublishToRAGResponse,
    RollbackDocumentRequest,
    UpdateWorkspaceDocumentRequest,
    WorkspaceDocumentDetailResponse,
    WorkspaceDocumentListResponse,
)
from modules.personal_chat.documents.service import WorkspaceDocumentService

router = APIRouter(
    prefix="/api/private/chat/documents",
    tags=["Personal Chat: Workspace Documents & Export"],
)


def _get_ingestion_pipeline_service(
    db: AsyncSession = Depends(get_async_db),
) -> Any:
    """Lazy DI provider avoiding heavy Docling/PyTorch imports during router module load."""
    from modules.rag.ingestion_pipeline.repository import IngestionRepository
    from modules.rag.ingestion_pipeline.service import IngestionPipelineService

    return IngestionPipelineService(ingestion_repo=IngestionRepository(db=db))


@router.post(
    "",
    summary="Create a new co-authored workspace document",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_workspace_document(
    payload: CreateWorkspaceDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> WorkspaceDocumentDetailResponse:
    logger.info("User {} creating workspace document '{}'.", user_id, payload.title)
    return await service.create_document(owner_user_id=user_id, payload=payload)


@router.get(
    "",
    summary="List workspace documents owned by current user",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_workspace_documents(
    folder_id: UUID | None = Query(default=None),
    conversation_id: UUID | None = Query(default=None),
    doc_status: WorkspaceDocStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> WorkspaceDocumentListResponse:
    return await service.list_documents(
        owner_user_id=user_id,
        folder_id=folder_id,
        conversation_id=conversation_id,
        status=doc_status,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    summary="Get a workspace document with its current revision",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_workspace_document(
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> WorkspaceDocumentDetailResponse:
    return await service.get_document(
        owner_user_id=user_id,
        document_id=document_id,
    )


@router.patch(
    "/{document_id}",
    summary="Update workspace document metadata (title, folder, status)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_workspace_document(
    document_id: UUID,
    payload: UpdateWorkspaceDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> WorkspaceDocumentDetailResponse:
    return await service.update_document(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.delete(
    "/{document_id}",
    summary="Delete a workspace document and all its revisions",
    status_code=status.HTTP_200_OK,
    response_model=DeleteWorkspaceDocumentResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_workspace_document(
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> DeleteWorkspaceDocumentResponse:
    return await service.delete_document(
        owner_user_id=user_id,
        document_id=document_id,
    )


@router.post(
    "/{document_id}/revisions",
    summary="Append a new immutable revision v(N+1) from a user edit",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentRevisionDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=40, window_sec=60))],
)
async def create_document_revision(
    document_id: UUID,
    payload: CreateDocumentRevisionRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> DocumentRevisionDetailResponse:
    return await service.create_revision(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.get(
    "/{document_id}/revisions",
    summary="List immutable revisions of a workspace document",
    status_code=status.HTTP_200_OK,
    response_model=DocumentRevisionListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_document_revisions(
    document_id: UUID,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> DocumentRevisionListResponse:
    return await service.list_revisions(
        owner_user_id=user_id,
        document_id=document_id,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}/revisions/{version_number}",
    summary="Get a specific immutable revision by version number",
    status_code=status.HTTP_200_OK,
    response_model=DocumentRevisionDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_document_revision(
    document_id: UUID,
    version_number: int,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> DocumentRevisionDetailResponse:
    return await service.get_revision(
        owner_user_id=user_id,
        document_id=document_id,
        version_number=version_number,
    )


@router.get(
    "/{document_id}/diff",
    summary="Compute unified diff between two document revisions",
    status_code=status.HTTP_200_OK,
    response_model=DocumentDiffResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_document_diff(
    document_id: UUID,
    from_version: int = Query(..., alias="from", ge=1),
    to_version: int = Query(..., alias="to", ge=1),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> DocumentDiffResponse:
    return await service.get_diff(
        owner_user_id=user_id,
        document_id=document_id,
        from_version=from_version,
        to_version=to_version,
    )


@router.post(
    "/{document_id}/rollback",
    summary="Rollback a document to a prior version by appending a new immutable revision",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentRevisionDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def rollback_workspace_document(
    document_id: UUID,
    payload: RollbackDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> DocumentRevisionDetailResponse:
    return await service.rollback_document(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.get(
    "/{document_id}/export",
    summary="Download a workspace document on-demand as .md, .docx, or .pdf",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def export_workspace_document(
    document_id: UUID,
    fmt: ExportFormat = Query(default="md", alias="format"),
    version: int | None = Query(default=None, ge=1),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
) -> Response:
    data, media_type, filename = await service.export_document(
        owner_user_id=user_id,
        document_id=document_id,
        fmt=fmt,
        version=version,
    )
    return Response(
        content=data,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post(
    "/{document_id}/publish-to-rag",
    summary="Finalize a workspace document and publish it into the user's RAG ingestion pipeline",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=PublishToRAGResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=10, window_sec=60))],
)
async def publish_workspace_document_to_rag(
    document_id: UUID,
    background_tasks: BackgroundTasks,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceDocumentService = Depends(),
    ingestion_service: Any = Depends(_get_ingestion_pipeline_service),
) -> PublishToRAGResponse:
    response, confirmed_docs = await service.publish_to_rag(
        owner_user_id=user_id,
        document_id=document_id,
        ingestion_service=ingestion_service,
    )
    if confirmed_docs:
        background_tasks.add_task(
            ingestion_service.run_ingestion_pipeline,
            documents=confirmed_docs,
            user_id=user_id,
        )
    return response
