from uuid import UUID

from pydantic import Field

from base.schema import BaseSchema
from modules.personal_chat.folders.schema import (
    DeleteResourceResponse,
    PinDocumentRequest,
    PinnedDocumentItem,
    PinnedDocumentListResponse,
    PinnedDocumentResponse,
)


class EffectiveChatContext(BaseSchema):
    """Resolved execution context injected into QueryRouter for a conversation turn."""

    conversation_id: UUID = Field(description="Active conversation UUID.")
    folder_id: UUID | None = Field(
        default=None,
        description="Parent folder UUID if the conversation belongs to a folder.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Merged Folder + Conversation custom instructions (None when both blank).",
    )
    effective_model: str = Field(
        description="Resolved LLM model (conversation override -> folder default -> MAIN_LLM_MODEL_NAME)."
    )
    pinned_document_ids: list[UUID] | None = Field(
        default=None,
        description="Deduplicated Folder + Conversation pinned document UUIDs, or None when unpinned.",
    )


__all__ = [
    "EffectiveChatContext",
    "PinDocumentRequest",
    "PinnedDocumentItem",
    "PinnedDocumentResponse",
    "PinnedDocumentListResponse",
    "DeleteResourceResponse",
]
