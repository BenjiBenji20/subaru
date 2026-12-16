from uuid import UUID

from fastapi import APIRouter, Depends, status

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.personal_chat.chat.schema import (
    DeleteResourceResponse,
    PinDocumentRequest,
    PinnedDocumentListResponse,
    PinnedDocumentResponse,
)
from modules.personal_chat.chat.service import ChatService

router = APIRouter(
    prefix="/api/private/chat/conversations",
    tags=["Personal Chat: Conversations & Pinned Documents"],
)


@router.post(
    "/{conversation_id}/documents",
    summary="Pin an owned RAG document to a conversation",
    status_code=status.HTTP_201_CREATED,
    response_model=PinnedDocumentResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def pin_conversation_document(
    conversation_id: UUID,
    payload: PinDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> PinnedDocumentResponse:
    return await service.pin_document(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        payload=payload,
    )


@router.get(
    "/{conversation_id}/documents",
    summary="List RAG documents pinned to a conversation",
    status_code=status.HTTP_200_OK,
    response_model=PinnedDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_conversation_documents(
    conversation_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> PinnedDocumentListResponse:
    return await service.list_pinned_documents(
        owner_user_id=user_id,
        conversation_id=conversation_id,
    )


@router.delete(
    "/{conversation_id}/documents/{document_id}",
    summary="Unpin a RAG document from a conversation",
    status_code=status.HTTP_200_OK,
    response_model=DeleteResourceResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def unpin_conversation_document(
    conversation_id: UUID,
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> DeleteResourceResponse:
    return await service.unpin_document(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        document_id=document_id,
    )
