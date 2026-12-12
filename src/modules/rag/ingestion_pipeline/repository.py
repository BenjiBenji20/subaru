from uuid import UUID

from fastapi import Depends
from sqlalchemy import update, select
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from modules.rag.ingestion_pipeline.model import (
    AssetType,
    ChunkAsset,
    Document,
    IngestedDocument,
    IngestionStatus,
    TabularTable,
)


class IngestionRepository:
    def __init__(self, db: AsyncSession = Depends(get_async_db)):
        self.db = db


    async def compare_hash_content(
        self, content_hash: str, collection_name: str
    ) -> UUID | None:
        stmt = (
            select(IngestedDocument.document_id)
            .where(IngestedDocument.content_hash == content_hash)
            .where(IngestedDocument.collection_name == collection_name)
            .where(IngestedDocument.ingested_at.is_not(None))
            .limit(1)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()


    async def create_documents(
        self, documents: list[dict], user_id: UUID | None = None
    ) -> list[Document]:
        if not documents:
            return []

        docs_to_create = [
            Document(
                source=document["source"],
                filename=document["filename"],
                file_type=document["file_type"],
                mime_type=document["mime_type"],
                file_size_bytes=document["file_size_bytes"],
                storage_key=document["storage_key"],
                user_id=user_id if user_id is not None else document.get("user_id"),
            )
            for document in documents
        ]

        self.db.add_all(docs_to_create)
        await self.db.flush()
        return docs_to_create


    async def create_ingested_document(self, data: dict, user_id: UUID | None = None) -> IngestedDocument:
        ingested = IngestedDocument(
            document_id=data["document_id"],
            user_id=user_id if user_id is not None else data.get("user_id"),
            collection_name=data["collection_name"],
            content_hash=data["content_hash"],
            chunking_strategy=data.get("chunking_strategy"),
            pdf_triage=data.get("pdf_triage"),
            embedding_model=data.get("embedding_model"),
            chunk_count=data.get("chunk_count"),
            error_message=data.get("error_message"),
            ingested_at=data.get("ingested_at"),
        )
        self.db.add(ingested)
        await self.db.flush()
        return ingested


    async def create_chunk_assets(
        self, assets: list[dict], user_id: UUID | None = None
    ) -> list[ChunkAsset]:
        if not assets:
            return []

        rows = [
            ChunkAsset(
                document_id=asset["document_id"],
                user_id=user_id if user_id is not None else asset.get("user_id"),
                chunk_id=asset["chunk_id"],
                asset_id=asset["asset_id"],
                asset_type=asset.get("asset_type", AssetType.IMAGE),
                storage_bucket=asset["storage_bucket"],
                storage_key=asset["storage_key"],
                mime_type=asset.get("mime_type", "image/png"),
                file_size_bytes=asset.get("file_size_bytes"),
                width=asset.get("width"),
                height=asset.get("height"),
                page=asset.get("page"),
                bbox=asset.get("bbox"),
                vlm_description=asset.get("vlm_description"),
                vlm_model=asset.get("vlm_model"),
            )
            for asset in assets
        ]

        self.db.add_all(rows)
        await self.db.flush()
        return rows


    async def create_tabular_tables(
        self, tables: list[dict], user_id: UUID | None = None
    ) -> list[TabularTable]:
        if not tables:
            return []

        rows = [
            TabularTable(
                document_id=table["document_id"],
                user_id=user_id if user_id is not None else table.get("user_id"),
                chunk_id=table.get("chunk_id"),
                sheet_name=table.get("sheet_name"),
                table_title=table.get("table_title"),
                duckdb_table_name=table["duckdb_table_name"],
                row_count=table.get("row_count", 0),
                column_count=table.get("column_count", 0),
                columns_schema=table.get("columns_schema", []),
                relationships_meta=table.get("relationships_meta", {}),
            )
            for table in tables
        ]

        self.db.add_all(rows)
        await self.db.flush()
        return rows


    async def update_document_status(self, id: UUID, new_status: IngestionStatus) -> bool:
        stmt = (
            update(Document)
            .where(Document.id == id)
            .where(Document.status != new_status)
            .values(status=new_status)
        )

        result = await self.db.execute(stmt)
        return (result.rowcount or 0) > 0
