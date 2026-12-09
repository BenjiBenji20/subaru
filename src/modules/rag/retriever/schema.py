from uuid import UUID

from pydantic import BaseModel, Field
from modules.rag.chunkings.schema import AssetMetadata, TabularTableMeta

class RetrievedChunk(BaseModel):
    chunk_id: UUID = Field(description="Qdrant point / DocumentChunk ID.")
    document_id: UUID | None = Field(default=None, description="Parent document ID.")
    score: float = Field(description="RRF fusion score (or reranker score after reranking).")
    chunk_type: str = Field(default="text", description="Chunk type: text | table | image | code.")
    content: str = Field(description="Raw chunk content.")
    embed_text: str | None = Field(default=None, description="Text used fordense embedding.")
    source: str | None = Field(default=None, description="Document sourceURI.")
    page: int | None = Field(default=None, description="Page or sheetnumber.")
    path: str | None = Field(default=None, description="Section hierarchypath.")
    parent_id: UUID | None = Field(default=None, description="Parent chunkID.")
    prev_id: UUID | None = Field(default=None, description="Previous siblingchunk ID.")
    next_id: UUID | None = Field(default=None, description="Next siblingchunk ID.")
    asset_metadata: AssetMetadata | None = Field(default=None, description="Image/table asset reference.")
    image_url: str | None = Field(
        default=None,
        description="Short-lived presigned HTTPS URL for an extracted S3 image asset."
    )
    tabular_schema: TabularTableMeta | None = Field(
        default=None,
        description="DuckDB table schema and FK metadata hydrated from ingestion.tabular_tables.",
    )
    