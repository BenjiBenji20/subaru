from collections.abc import Iterable
from uuid import UUID

from pydantic import BaseModel, Field

from modules.rag.retriever.schema import RetrievedChunk


class ToolRequestScope(BaseModel):
    """Per-request security and deduplication scope shared with MCP tool services."""

    user_id: UUID | None = Field(
        default=None,
        description="Owning user ID used to scope document retrieval and tool execution.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation thread ID used to isolate turn memory lookups.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional document ID allowlist enforced during retrieval expansion.",
    )
    allowed_asset_keys: set[str] = Field(
        default_factory=set,
        description="S3 asset keys present in active chunks that vision inspection may access.",
    )
    seen_chunk_ids: set[UUID] = Field(
        default_factory=set,
        description="Chunk IDs already shown to the model so re-retrieval avoids duplicates.",
    )

    def register_chunks(self, chunks: Iterable[RetrievedChunk]) -> None:
        """Record newly surfaced chunks and any S3 image asset keys they reference."""
        for chunk in chunks:
            self.seen_chunk_ids.add(chunk.chunk_id)
            if (
                chunk.asset_metadata is not None
                and chunk.asset_metadata.asset_key
                and chunk.asset_metadata.asset_key.startswith("s3://")
            ):
                self.allowed_asset_keys.add(chunk.asset_metadata.asset_key)
