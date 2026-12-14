from uuid import UUID

from pydantic import BaseModel, Field

from modules.rag.retriever.schema import RetrievedChunk


class ValidatedSearchParams(BaseModel):
    """Sanitized parameters for semantic chunk re-retrieval."""

    query: str = Field(description="Cleaned semantic search query.")
    chunk_types: list[str] | None = Field(
        default=None,
        description="Optional validated chunk type filter.",
    )
    top_k: int = Field(description="Capped number of chunks to return.")
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional enforced document ID filter from request scope.",
    )
    exclude_chunk_ids: set[UUID] = Field(
        default_factory=set,
        description="Previously seen chunk IDs to deduplicate.",
    )


class ValidatedExpandParams(BaseModel):
    """Sanitized parameters for structural chunk neighbor expansion."""

    chunk_id: UUID = Field(description="Target chunk ID to expand around.")
    include_prev: bool = Field(default=True, description="Whether to fetch prev_id neighbor.")
    include_next: bool = Field(default=True, description="Whether to fetch next_id neighbor.")
    include_parent: bool = Field(default=False, description="Whether to fetch parent_id chunk.")
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional enforced document ID filter from request scope.",
    )


class ExpandContextResponse(BaseModel):
    """Hydrated neighboring and parent chunks fetched around a target chunk."""

    anchor_chunk_id: UUID = Field(
        description="Target chunk ID around which context was expanded.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Hydrated neighboring/parent chunks ordered as parent, prev, next.",
    )
    count: int = Field(
        default=0,
        ge=0,
        description="Total number of neighboring chunks returned.",
    )


class SearchChunksResponse(BaseModel):
    """Hydrated document chunks returned by a semantic re-retrieval search."""

    query: str = Field(
        description="Cleaned search query executed against the document store.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Freshly retrieved, reranked, and hydrated document chunks.",
    )
    count: int = Field(
        default=0,
        ge=0,
        description="Total number of chunks returned.",
    )
