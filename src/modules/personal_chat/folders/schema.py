from datetime import datetime
from uuid import UUID

from pydantic import Field, field_validator

from base.schema import BaseSchema
from modules.personal_chat.folders.model import Visibility
from modules.rag.ingestion_pipeline.model import IngestionStatus
from utils.schema_response import SchemaResponseDetails


# =====================================================================
# Folder Request / Response DTOs (BaseSchema -> camelCase JSON)
# =====================================================================


class CreateFolderRequest(BaseSchema):
    """Payload to create a personal chat folder with reusable instructions."""

    name: str = Field(
        min_length=1,
        max_length=120,
        description="Unique folder name per user.",
    )
    description: str | None = Field(
        default=None,
        max_length=500,
        description="Optional short summary of the folder's scope.",
    )
    custom_instructions: str | None = Field(
        default=None,
        max_length=8000,
        description="Standing instructions automatically injected into chats in this folder.",
    )
    default_model: str | None = Field(
        default=None,
        max_length=128,
        description="Optional default LLM model override for chats in this folder.",
    )

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Folder name must not be blank.")
        return cleaned

    @field_validator("description", "custom_instructions", "default_model")
    @classmethod
    def clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class UpdateFolderRequest(BaseSchema):
    """Partial update payload for an existing folder (only provided fields change)."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    custom_instructions: str | None = Field(default=None, max_length=8000)
    default_model: str | None = Field(default=None, max_length=128)
    is_archived: bool | None = Field(default=None)

    @field_validator("name")
    @classmethod
    def clean_optional_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Folder name must not be blank.")
        return cleaned

    @field_validator("description", "custom_instructions", "default_model")
    @classmethod
    def clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class PinnedDocumentItem(BaseSchema):
    """Metadata of an uploaded RAG document pinned to a folder or conversation."""

    document_id: UUID = Field(description="Pinned `ingestion.documents.id` UUID.")
    filename: str = Field(description="Original filename of the pinned document.")
    file_type: str = Field(description="Document file type/extension.")
    mime_type: str | None = Field(default=None, description="MIME type if known.")
    file_size_bytes: int | None = Field(default=None, description="File size in bytes.")
    status: IngestionStatus = Field(description="Current ingestion status.")
    pinned_at: datetime = Field(description="UTC timestamp when the document was pinned.")


class FolderResponse(BaseSchema):
    """Core representation of a personal chat folder."""

    id: UUID
    owner_user_id: UUID
    name: str
    description: str | None = None
    custom_instructions: str | None = None
    default_model: str | None = None
    visibility: Visibility = Visibility.PRIVATE
    is_archived: bool = False
    pinned_document_count: int = 0
    created_at: datetime
    updated_at: datetime


class FolderDetailResponse(BaseSchema):
    """Single-folder response including pinned RAG document metadata."""

    folder: FolderResponse
    pinned_documents: list[PinnedDocumentItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class FolderListResponse(BaseSchema):
    """Paginated list of personal folders owned by the current user."""

    folders: list[FolderResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


# =====================================================================
# Shared Pinned RAG Document Request / Response DTOs
# =====================================================================


class PinDocumentRequest(BaseSchema):
    """Payload to pin an owned RAG document to a folder or conversation."""

    document_id: UUID = Field(
        description="UUID of an owned document in `ingestion.documents` to pin."
    )


class PinnedDocumentResponse(BaseSchema):
    """Response returned after pinning a RAG document."""

    pinned_document: PinnedDocumentItem
    response_details: SchemaResponseDetails


class PinnedDocumentListResponse(BaseSchema):
    """List of RAG documents pinned to a folder or conversation."""

    pinned_documents: list[PinnedDocumentItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class DeleteResourceResponse(BaseSchema):
    """Standard confirmation payload for delete / unpin operations."""

    deleted: bool = True
    resource_id: UUID
    response_details: SchemaResponseDetails
