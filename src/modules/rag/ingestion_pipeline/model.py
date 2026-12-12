from datetime import datetime
from enum import Enum
from typing import Any, TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk
from modules.rag.chunkings.schema import PDFTriage

if TYPE_CHECKING:
    from modules.system.authentication.auth_model import User

INGESTION_SCHEMA = "ingestion"


class IngestionStatus(str, Enum):
    PENDING = "pending"
    CHUNKING = "chunking"
    ENRICHING = "enriching"  # VLM image transcription
    EMBEDDING = "embedding"
    INDEXING = "indexing"    # Qdrant / DuckDB upsert
    COMPLETED = "completed"
    FAILED = "failed"


class AssetType(str, Enum):
    IMAGE = "image"
    CHART = "chart"
    SCANNED_TABLE = "scanned_table"


class Document(TimestampMixin, Base):
    """User-facing uploaded document model."""

    __tablename__ = "documents"
    __table_args__ = {"schema": INGESTION_SCHEMA}

    id: Mapped[uuid_pk]
    user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    source: Mapped[str] = mapped_column(String(500), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    mime_type: Mapped[str | None] = mapped_column(String(128))
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    storage_key: Mapped[str | None] = mapped_column(String(512), unique=True)
    status: Mapped[IngestionStatus] = mapped_column(
        SAEnum(
            IngestionStatus,
            name="ingestion_status_enum",
            schema=INGESTION_SCHEMA,
            values_callable=lambda e: [m.value for m in e],
        ),
        default=IngestionStatus.PENDING,
        nullable=False,
        index=True,
    )

    # Relationships
    ingested_documents: Mapped[list["IngestedDocument"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    assets: Mapped[list["ChunkAsset"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    tabular_tables: Mapped[list["TabularTable"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    owner: Mapped["User | None"] = relationship(
        "User",
        foreign_keys="[Document.user_id]",
        viewonly=True,
        back_populates="documents",
    )


class IngestedDocument(TimestampMixin, Base):
    """Internal ingestion tracking model."""

    __tablename__ = "ingested_documents"
    __table_args__ = {"schema": INGESTION_SCHEMA}

    id: Mapped[uuid_pk]
    user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{INGESTION_SCHEMA}.documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    collection_name: Mapped[str] = mapped_column(String(255), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    chunking_strategy: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    pdf_triage: Mapped[PDFTriage | None] = mapped_column(
        SAEnum(
            PDFTriage,
            name="pdf_triage_enum",
            schema=INGESTION_SCHEMA,
            values_callable=lambda e: [m.value for m in e],
        ),
        nullable=True,
    )
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    chunk_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    document: Mapped["Document"] = relationship(back_populates="ingested_documents")


class ChunkAsset(TimestampMixin, Base):
    """Extracted image / chart / scanned table stored in S3, linked to its Document & Qdrant chunk."""

    __tablename__ = "chunk_assets"
    __table_args__ = (
        UniqueConstraint("document_id", "asset_id", name="uq_chunk_assets_doc_asset"),
        {"schema": INGESTION_SCHEMA},
    )

    id: Mapped[uuid_pk]
    user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{INGESTION_SCHEMA}.documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Soft reference to Qdrant point ID (DocumentChunk.id)
    chunk_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
        index=True,
    )

    # Maps directly to AssetMetadata in src/rag/chunkings/schema.py
    asset_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    asset_type: Mapped[AssetType] = mapped_column(
        SAEnum(
            AssetType,
            name="asset_type_enum",
            schema=INGESTION_SCHEMA,
            values_callable=lambda e: [m.value for m in e],
        ),
        default=AssetType.IMAGE,
        nullable=False,
    )
    storage_bucket: Mapped[str] = mapped_column(String(128), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    mime_type: Mapped[str] = mapped_column(String(64), default="image/png", nullable=False)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    page: Mapped[int | None] = mapped_column(Integer)
    bbox: Mapped[list[int] | None] = mapped_column(JSONB)  # PDF [x0,y0,x1,y1] or Excel [min_c,min_r,max_c,max_r]

    # Multimodal VLM transcription provenance
    vlm_description: Mapped[str | None] = mapped_column(Text)  # DocumentChunk.content
    vlm_model: Mapped[str | None] = mapped_column(String(128))

    document: Mapped["Document"] = relationship(back_populates="assets")


class TabularTable(TimestampMixin, Base):
    """Registry linking Excel/CSV Qdrant chunks to persisted DuckDB tables for SQL/Agentic RAG."""

    __tablename__ = "tabular_tables"
    __table_args__ = (
        UniqueConstraint("document_id", "duckdb_table_name", name="uq_tabular_tables_doc_table"),
        {"schema": INGESTION_SCHEMA},
    )

    id: Mapped[uuid_pk]
    user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{INGESTION_SCHEMA}.documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Optional soft reference to Qdrant schema-summary chunk ID (DocumentChunk.id)
    chunk_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        index=True,
    )

    sheet_name: Mapped[str | None] = mapped_column(String(255))
    table_title: Mapped[str | None] = mapped_column(String(255))
    duckdb_table_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    row_count: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"), nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"), nullable=False)
    columns_schema: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    relationships_meta: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(back_populates="tabular_tables")
