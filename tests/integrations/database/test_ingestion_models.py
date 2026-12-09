from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from modules.rag.chunkings.schema import PDFTriage
from modules.rag.ingestion_pipeline.model import (
    AssetType,
    ChunkAsset,
    Document,
    IngestedDocument,
    IngestionStatus,
    TabularTable,
)


def _make_document(**overrides) -> Document:
    defaults = {
        "source": "https://example.test/sample.pdf",
        "filename": "sample.pdf",
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "file_size_bytes": 1024,
    }
    defaults.update(overrides)
    return Document(**defaults)


def _make_ingested_document(document_id, **overrides) -> IngestedDocument:
    defaults = {
        "document_id": document_id,
        "collection_name": "hybrid-agentic-rag_test",
        "content_hash": "a" * 64,
        "chunking_strategy": "pdf_docling_image_table",
        "pdf_triage": PDFTriage.DOCLING_IMAGE_TABLE,
    }
    defaults.update(overrides)
    return IngestedDocument(**defaults)


@pytest.mark.asyncio
class TestIngestionModelConstraints:
    async def test_document_with_ingested_record_assets_and_tabular_tables_persists(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        doc = _make_document(storage_key=f"documents/{uuid4()}/sample.pdf")
        mock_postgres_session.add(doc)
        await mock_postgres_session.flush()

        ingested = _make_ingested_document(document_id=doc.id)
        asset = ChunkAsset(
            document_id=doc.id,
            chunk_id=uuid4(),
            asset_id="sample_aaaa_001",
            asset_type=AssetType.IMAGE,
            storage_bucket="project-storage",
            storage_key=f"assets/{doc.id}/sample_aaaa_001.png",
            bbox=[0, 0, 100, 100],
            vlm_description="Architecture diagram",
        )
        table = TabularTable(
            document_id=doc.id,
            chunk_id=uuid4(),
            sheet_name="Summary",
            table_title="Q1 Metrics",
            duckdb_table_name=f"sample__summary__{doc.id.hex[:8]}",
            row_count=10,
            column_count=4,
            columns_schema=[{"name": "metric", "dtype": "varchar"}],
        )
        mock_postgres_session.add_all([ingested, asset, table])
        await mock_postgres_session.commit()

        fetched_doc = await mock_postgres_session.get(Document, doc.id)
        fetched_ingested = await mock_postgres_session.get(IngestedDocument, ingested.id)
        assert fetched_doc is not None
        assert fetched_doc.status == IngestionStatus.PENDING
        assert fetched_ingested is not None
        assert fetched_ingested.document_id == doc.id
        assert fetched_ingested.pdf_triage == PDFTriage.DOCLING_IMAGE_TABLE
        assert fetched_ingested.chunk_count is None
        assert fetched_ingested.error_message is None

        # Verify FastAPI get_async_db() also shares the same isolated session
        async for dep_session in get_async_db():
            dep_doc = await dep_session.get(Document, doc.id)
            assert dep_doc is not None
            assert dep_doc.id == doc.id

    async def test_unique_storage_key_constraint_enforced(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        shared_key = f"documents/{uuid4()}/duplicate.pdf"
        mock_postgres_session.add(_make_document(storage_key=shared_key))
        await mock_postgres_session.commit()

        mock_postgres_session.add(_make_document(storage_key=shared_key))
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

    async def test_chunk_asset_composite_unique_constraint(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        doc1 = _make_document()
        doc2 = _make_document()
        mock_postgres_session.add_all([doc1, doc2])
        await mock_postgres_session.flush()

        # Different documents MAY reuse the same asset_id
        mock_postgres_session.add_all(
            [
                ChunkAsset(
                    document_id=doc1.id,
                    chunk_id=uuid4(),
                    asset_id="report_1234_001",
                    storage_bucket="project-storage",
                    storage_key=f"assets/{doc1.id}/001.png",
                ),
                ChunkAsset(
                    document_id=doc2.id,
                    chunk_id=uuid4(),
                    asset_id="report_1234_001",
                    storage_bucket="project-storage",
                    storage_key=f"assets/{doc2.id}/001.png",
                ),
            ]
        )
        await mock_postgres_session.commit()

        # Same document + same asset_id MUST fail uq_chunk_assets_doc_asset
        mock_postgres_session.add(
            ChunkAsset(
                document_id=doc1.id,
                chunk_id=uuid4(),
                asset_id="report_1234_001",
                storage_bucket="project-storage",
                storage_key=f"assets/{doc1.id}/001_dup.png",
            )
        )
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

    async def test_foreign_key_constraint_rejects_missing_document(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        orphan_ingested = _make_ingested_document(document_id=uuid4())
        mock_postgres_session.add(orphan_ingested)
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

        orphan_asset = ChunkAsset(
            document_id=uuid4(),
            chunk_id=uuid4(),
            asset_id="orphan_001",
            storage_bucket="project-storage",
            storage_key=f"assets/{uuid4()}/orphan.png",
        )
        mock_postgres_session.add(orphan_asset)
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

    async def test_delete_document_cascades_children(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        doc = _make_document()
        mock_postgres_session.add(doc)
        await mock_postgres_session.flush()

        ingested = _make_ingested_document(document_id=doc.id)
        asset = ChunkAsset(
            document_id=doc.id,
            chunk_id=uuid4(),
            asset_id="cascade_001",
            storage_bucket="project-storage",
            storage_key=f"assets/{doc.id}/cascade.png",
        )
        table = TabularTable(
            document_id=doc.id,
            duckdb_table_name=f"cascade_tbl_{doc.id.hex[:8]}",
        )
        mock_postgres_session.add_all([ingested, asset, table])
        await mock_postgres_session.commit()

        await mock_postgres_session.delete(doc)
        await mock_postgres_session.commit()

        remaining_ingested = (
            await mock_postgres_session.scalars(
                select(IngestedDocument).where(IngestedDocument.id == ingested.id)
            )
        ).all()
        remaining_assets = (
            await mock_postgres_session.scalars(
                select(ChunkAsset).where(ChunkAsset.id == asset.id)
            )
        ).all()
        remaining_tables = (
            await mock_postgres_session.scalars(
                select(TabularTable).where(TabularTable.id == table.id)
            )
        ).all()

        assert remaining_ingested == []
        assert remaining_assets == []
        assert remaining_tables == []

    async def test_tabular_table_composite_unique_constraint(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        doc = _make_document(file_type="xlsx", filename="metrics.xlsx")
        mock_postgres_session.add(doc)
        await mock_postgres_session.flush()

        table_name = f"metrics__sheet1__{doc.id.hex[:8]}"
        mock_postgres_session.add(
            TabularTable(document_id=doc.id, duckdb_table_name=table_name)
        )
        await mock_postgres_session.commit()

        mock_postgres_session.add(
            TabularTable(document_id=doc.id, duckdb_table_name=table_name)
        )
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

    async def test_transaction_rollback_leaves_no_persisted_rows(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        fixed_key = "documents/rollback-isolation-sentinel.pdf"
        mock_postgres_session.add(_make_document(storage_key=fixed_key))
        await mock_postgres_session.commit()

        found = await mock_postgres_session.scalar(
            select(Document).where(Document.storage_key == fixed_key)
        )
        assert found is not None
