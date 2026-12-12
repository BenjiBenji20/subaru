from enum import Enum
from typing import Any
from uuid import UUID

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

# ====================
# PDF DOCUMENT
# ====================
class DocumentMetadata(BaseModel):
    source: str = Field(max_length=500, description="Chunk source.")
    page: int | None = Field(default=None, description="Chunk page.")
    path: str | None = Field(default=None, description="Hierarchical representation of chunk. e.g: Results > Model Comparison.")
    parent_id: UUID | None = Field(default=None, description="Chunk's parent id where this chunks under to.")
    prev_id: UUID | None = Field(default=None, description="Previous chunk neighbor for context expansion")
    next_id: UUID | None = Field(default=None, description="Next chunk neighbor for context expansion")
    content_hash: str | None = Field(default=None, description="skip re-ingesting unchanged files")
    user_id: UUID | None = Field(default=None, description="Owning user ID for vector-level scoping of this chunk.")


class AssetMetadata(BaseModel):
    bbox: list[int] = Field(default=[], description="Chunk's bounding boxes. Useful to navigate an image.")
    asset_id: str = Field(description="Format: source_asset_number: https://...Ann Frank_001")
    asset_key: str | None = Field(default=None, description="https//.../tbl_0003.png or gcs://... or /c/Users/.../image.png")


class DocumentChunk(BaseModel):
    id: UUID = Field(description="Chunk ID")
    document_id: UUID = Field(description="Document/File ID")
    type: str = Field(default="text", description="Chunk type: text | table | image") 
    embed_text: str | None = None
    content: str | None  = Field(default=None, description="Chunk content: text or table: <table>...</table>")
    metadata: DocumentMetadata
    asset_metadata: AssetMetadata | None = Field(default=None, description="Use only for image & scanned table assets.")
    # additional fields (improvements): version, ingested_at


class TabularTableMeta(BaseModel):
    """Metadata describing a tabular block persisted to DuckDB for ingestion.tabular_tables."""

    chunk_id: UUID | None = Field(
        default=None,
        description="Soft reference to the Level-0 schema summary DocumentChunk ID stored in Qdrant.",
    )
    sheet_name: str | None = Field(
        default=None,
        max_length=255,
        description="Worksheet name (or CSV/TSV file stem) where the table originated.",
    )
    table_title: str | None = Field(
        default=None,
        max_length=255,
        description="Detected table title or heading above the tabular block.",
    )
    duckdb_table_name: str = Field(
        max_length=255,
        description="Exact sanitized table name persisted inside DuckDB for SQL queries.",
    )
    row_count: int = Field(
        default=0,
        ge=0,
        description="Total number of data rows stored in the DuckDB table.",
    )
    column_count: int = Field(
        default=0,
        ge=0,
        description="Total number of columns stored in the DuckDB table.",
    )
    columns_schema: list[dict[str, Any]] = Field(
        default_factory=list,
        description="List of column definitions (SQL column name, original header, dtype, and nullability).",
    )
    relationships_meta: dict[str, Any] = Field(
        default_factory=dict,
        description="Detected foreign-key relationships mapping SQL column names to referenced DuckDB tables and columns.",
    )


class ChunkResult(BaseModel):
    """Unified output returned by chunk_with_assets() and FactoryChunker."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunks: list[DocumentChunk] = Field(
        default_factory=list,
        description="All extracted document chunks ready for embedding and vector indexing.",
    )
    image_assets: list[tuple[DocumentChunk, Image.Image]] = Field(
        default_factory=list,
        description="Extracted (image chunk, PIL image) pairs to upload to S3 and persist as ChunkAsset rows.",
    )
    tabular_tables: list[TabularTableMeta] = Field(
        default_factory=list,
        description="Metadata for tabular blocks persisted in DuckDB, used to populate ingestion.tabular_tables.",
    )


class PDFTriage(str, Enum):
    """Use as triage for pdf file whether elements: table or image are found"""
    FAST_CHUNKING = "fast_chunking" # no table or image in pdf
    DOCLING_TABLE_ONLY = "pdf_table_only"
    DOCLING_IMAGE_ONLY = "pdf_image_only"
    DOCLING_IMAGE_TABLE = "pdf_image_table"
