from datetime import datetime, timezone
from uuid import UUID

from fastapi import Depends
from sqlalchemy.exc import IntegrityError

from core.settings import settings
from exceptions.app_exception import ConflictException, NotFoundException
from modules.personal_chat.chat.model import ConversationDocument
from modules.personal_chat.chat.repository import ChatRepository
from modules.personal_chat.chat.schema import (
    DeleteResourceResponse,
    EffectiveChatContext,
    PinDocumentRequest,
    PinnedDocumentItem,
    PinnedDocumentListResponse,
    PinnedDocumentResponse,
)
from modules.rag.ingestion_pipeline.model import Document
from utils.schema_response import SchemaResponseDetails


def _conv_pin_to_item(
    pin: ConversationDocument,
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


class ChatService:
    """Business logic for conversation pinned RAG documents and effective context resolution."""

    def __init__(self, repo: ChatRepository = Depends()) -> None:
        self.repo = repo

    async def pin_document(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        payload: PinDocumentRequest,
    ) -> PinnedDocumentResponse:
        conversation = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conversation is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        # Cross-tenant pinning guard: strictly verify document ownership in ingestion.documents
        doc = await self.repo.get_owned_document(
            owner_user_id=owner_user_id,
            document_id=payload.document_id,
        )
        if doc is None:
            raise NotFoundException(
                message="Document not found.",
                error_code="DOCUMENT_NOT_FOUND",
            )

        existing = await self.repo.get_conversation_pin(
            conversation_id=conversation_id,
            document_id=payload.document_id,
        )
        if existing is not None:
            raise ConflictException(
                message="Document is already pinned to this conversation.",
                error_code="DOCUMENT_ALREADY_PINNED",
            )

        try:
            pin = await self.repo.pin_document_to_conversation(
                conversation_id=conversation_id,
                document_id=payload.document_id,
                pinned_by_user_id=owner_user_id,
            )
            await self.repo.db.commit()
        except IntegrityError as exc:
            await self.repo.db.rollback()
            raise ConflictException(
                message="Document is already pinned to this conversation.",
                error_code="DOCUMENT_ALREADY_PINNED",
            ) from exc
        except Exception:
            await self.repo.db.rollback()
            raise

        return PinnedDocumentResponse(
            pinned_document=_conv_pin_to_item(pin, doc),
            response_details=SchemaResponseDetails(
                status=True,
                description="Document pinned to conversation successfully.",
                count=1,
            ),
        )

    async def list_pinned_documents(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> PinnedDocumentListResponse:
        conversation = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conversation is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        pins = await self.repo.list_conversation_pins(conversation_id=conversation_id)
        items = [
            _conv_pin_to_item(pin, pin.document)
            for pin in pins
            if pin.document is not None
        ]
        return PinnedDocumentListResponse(
            pinned_documents=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation pinned documents retrieved successfully.",
                count=len(items),
            ),
        )

    async def unpin_document(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        document_id: UUID,
    ) -> DeleteResourceResponse:
        conversation = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conversation is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        try:
            removed = await self.repo.unpin_document_from_conversation(
                conversation_id=conversation_id,
                document_id=document_id,
            )
            if not removed:
                raise NotFoundException(
                    message="Pinned document not found in this conversation.",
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
                description="Document unpinned from conversation successfully.",
                count=1,
            ),
        )

    async def resolve_effective_context(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> EffectiveChatContext:
        """Merge Folder + Conversation custom instructions, model override, and pinned RAG docs."""
        conversation = await self.repo.get_conversation_with_effective_context(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conversation is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        folder = conversation.folder

        # 1. Merge custom instructions (Folder baseline -> Conversation override/addendum)
        instruction_parts: list[str] = []
        if folder is not None and (folder.custom_instructions or "").strip():
            instruction_parts.append(folder.custom_instructions.strip())
        if (conversation.custom_instructions or "").strip():
            instruction_parts.append(conversation.custom_instructions.strip())
        merged_instructions = "\n\n".join(instruction_parts) if instruction_parts else None

        # 2. Resolve model precedence: conversation.model_override -> folder.default_model -> MAIN_LLM_MODEL_NAME
        conv_model = (conversation.model_override or "").strip() or None
        folder_model = (
            (folder.default_model or "").strip() or None if folder is not None else None
        )
        effective_model = conv_model or folder_model or settings.MAIN_LLM_MODEL_NAME

        # 3. Merge distinct pinned document UUIDs (None when zero pins -> search all user docs)
        ordered_doc_ids: list[UUID] = []
        seen_ids: set[UUID] = set()
        if folder is not None:
            for pin in folder.pinned_documents or []:
                if pin.document_id not in seen_ids:
                    seen_ids.add(pin.document_id)
                    ordered_doc_ids.append(pin.document_id)
        for pin in conversation.pinned_documents or []:
            if pin.document_id not in seen_ids:
                seen_ids.add(pin.document_id)
                ordered_doc_ids.append(pin.document_id)

        return EffectiveChatContext(
            conversation_id=conversation.id,
            folder_id=conversation.folder_id,
            custom_instructions=merged_instructions,
            effective_model=effective_model,
            pinned_document_ids=ordered_doc_ids if ordered_doc_ids else None,
        )
