from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field, field_validator

from base.schema import BaseSchema
from modules.personal_chat.chat.model import Visibility
from modules.personal_chat.documents.model import (
    DocAuthorType,
    DocContentFormat,
    WorkspaceDocStatus,
    WorkspaceDocType,
)
from utils.schema_response import SchemaResponseDetails

ExportFormat = Literal["md", "docx", "pdf"]


class CreateWorkspaceDocumentRequest(BaseSchema):
    """Payload to create a new co-authored workspace document with initial v1 revision."""

    title: str = Field(min_length=1, max_length=255)
    doc_type: WorkspaceDocType = Field(default=WorkspaceDocType.DOCUMENT)
    content_format: DocContentFormat = Field(default=DocContentFormat.MARKDOWN)
    folder_id: UUID | None = Field(default=None)
    conversation_id: UUID | None = Field(default=None)
    initial_content: str = Field(default="", max_length=2_000_000)
    change_summary: str | None = Field(default=None, max_length=500)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title must not be blank.")
        return cleaned


class UpdateWorkspaceDocumentRequest(BaseSchema):
    """Partial update for workspace document metadata (title, folder, status)."""

    title: str | None = Field(default=None, min_length=1, max_length=255)
    folder_id: UUID | None = Field(default=None)
    status: WorkspaceDocStatus | None = Field(default=None)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title must not be blank.")
        return cleaned


class CreateDocumentRevisionRequest(BaseSchema):
    """Payload to append a new immutable revision v(N+1) from a user edit."""

    content_text: str = Field(max_length=2_000_000)
    change_summary: str | None = Field(default=None, max_length=500)
    source_message_id: UUID | None = Field(default=None)


class RollbackDocumentRequest(BaseSchema):
    """Payload to restore a prior revision by appending a new immutable version."""

    target_version: int = Field(ge=1)
    change_summary: str | None = Field(default=None, max_length=500)


class DocumentRevisionResponse(BaseSchema):
    """Immutable Markdown/plain-text snapshot of one document revision."""

    id: UUID
    document_id: UUID
    version_number: int
    author_type: DocAuthorType
    author_user_id: UUID | None = None
    source_message_id: UUID | None = None
    change_summary: str | None = None
    content_text: str
    content_hash: str
    created_at: datetime


class WorkspaceDocumentSummaryResponse(BaseSchema):
    """Workspace document metadata summary (without full revision text)."""

    id: UUID
    owner_user_id: UUID
    folder_id: UUID | None = None
    conversation_id: UUID | None = None
    published_ingestion_document_id: UUID | None = None
    title: str
    doc_type: WorkspaceDocType
    content_format: DocContentFormat
    status: WorkspaceDocStatus
    visibility: Visibility
    current_version: int
    current_revision_id: UUID | None = None
    is_locked: bool = False
    locked_by_run_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceDocumentDetailResponse(BaseSchema):
    document: WorkspaceDocumentSummaryResponse
    current_revision: DocumentRevisionResponse | None = None
    response_details: SchemaResponseDetails


class WorkspaceDocumentListResponse(BaseSchema):
    documents: list[WorkspaceDocumentSummaryResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class DocumentRevisionDetailResponse(BaseSchema):
    revision: DocumentRevisionResponse
    deduplicated: bool = False
    response_details: SchemaResponseDetails


class DocumentRevisionListResponse(BaseSchema):
    document_id: UUID
    revisions: list[DocumentRevisionResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class DocumentDiffResponse(BaseSchema):
    document_id: UUID
    from_version: int
    to_version: int
    unified_diff: str
    added_lines: int
    removed_lines: int
    changed: bool
    response_details: SchemaResponseDetails


class PublishToRAGResponse(BaseSchema):
    document: WorkspaceDocumentSummaryResponse
    ingestion_document_id: UUID
    ingestion_status: str
    storage_key: str
    response_details: SchemaResponseDetails


class DeleteWorkspaceDocumentResponse(BaseSchema):
    deleted: bool
    document_id: UUID
    response_details: SchemaResponseDetails


__all__ = [
    "ExportFormat",
    "CreateWorkspaceDocumentRequest",
    "UpdateWorkspaceDocumentRequest",
    "CreateDocumentRevisionRequest",
    "RollbackDocumentRequest",
    "DocumentRevisionResponse",
    "WorkspaceDocumentSummaryResponse",
    "WorkspaceDocumentDetailResponse",
    "WorkspaceDocumentListResponse",
    "DocumentRevisionDetailResponse",
    "DocumentRevisionListResponse",
    "DocumentDiffResponse",
    "PublishToRAGResponse",
    "DeleteWorkspaceDocumentResponse",
]
