from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from loguru import logger

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.personal_chat.folders.schema import (
    CreateFolderRequest,
    DeleteResourceResponse,
    FolderDetailResponse,
    FolderListResponse,
    PinDocumentRequest,
    PinnedDocumentListResponse,
    PinnedDocumentResponse,
    UpdateFolderRequest,
)
from modules.personal_chat.folders.service import FolderService

router = APIRouter(
    prefix="/api/private/chat/folders",
    tags=["Personal Chat: Folders & Pinned Documents"],
)


@router.post(
    "",
    summary="Create a personal chat folder",
    status_code=status.HTTP_201_CREATED,
    response_model=FolderDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_folder(
    payload: CreateFolderRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: FolderService = Depends(),
) -> FolderDetailResponse:
    logger.info("User {} creating personal chat folder '{}'.", user_id, payload.name)
    return await service.create_folder(owner_user_id=user_id, payload=payload)


@router.get(
    "",
    summary="List personal chat folders owned by current user",
    status_code=status.HTTP_200_OK,
    response_model=FolderListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_folders(
    include_archived: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: FolderService = Depends(),
) -> FolderListResponse:
    return await service.list_folders(
        owner_user_id=user_id,
        include_archived=include_archived,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{folder_id}",
    summary="Get a personal chat folder and its pinned documents",
    status_code=status.HTTP_200_OK,
    response_model=FolderDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_folder(
    folder_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: FolderService = Depends(),
) -> FolderDetailResponse:
    return await service.get_folder(owner_user_id=user_id, folder_id=folder_id)


@router.patch(
    "/{folder_id}",
    summary="Update a personal chat folder",
    status_code=status.HTTP_200_OK,
    response_model=FolderDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_folder(
    folder_id: UUID,
    payload: UpdateFolderRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: FolderService = Depends(),
) -> FolderDetailResponse:
    return await service.update_folder(
        owner_user_id=user_id,
        folder_id=folder_id,
        payload=payload,
    )


@router.delete(
    "/{folder_id}",
    summary="Delete a personal chat folder",
    status_code=status.HTTP_200_OK,
    response_model=DeleteResourceResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_folder(
    folder_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: FolderService = Depends(),
) -> DeleteResourceResponse:
    logger.info("User {} deleting personal chat folder {}.", user_id, folder_id)
    return await service.delete_folder(owner_user_id=user_id, folder_id=folder_id)


@router.post(
    "/{folder_id}/documents",
    summary="Pin an owned RAG document to a folder",
    status_code=status.HTTP_201_CREATED,
    response_model=PinnedDocumentResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def pin_folder_document(
    folder_id: UUID,
    payload: PinDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: FolderService = Depends(),
) -> PinnedDocumentResponse:
    return await service.pin_document(
        owner_user_id=user_id,
        folder_id=folder_id,
        payload=payload,
    )


@router.get(
    "/{folder_id}/documents",
    summary="List RAG documents pinned to a folder",
    status_code=status.HTTP_200_OK,
    response_model=PinnedDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_folder_documents(
    folder_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: FolderService = Depends(),
) -> PinnedDocumentListResponse:
    return await service.list_pinned_documents(
        owner_user_id=user_id,
        folder_id=folder_id,
    )


@router.delete(
    "/{folder_id}/documents/{document_id}",
    summary="Unpin a RAG document from a folder",
    status_code=status.HTTP_200_OK,
    response_model=DeleteResourceResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def unpin_folder_document(
    folder_id: UUID,
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: FolderService = Depends(),
) -> DeleteResourceResponse:
    return await service.unpin_document(
        owner_user_id=user_id,
        folder_id=folder_id,
        document_id=document_id,
    )
