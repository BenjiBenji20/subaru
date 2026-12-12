from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from modules.rag.ingestion_pipeline.model import AssetType, ChunkAsset, Document, TabularTable
from modules.rag.ingestion_pipeline.repository import IngestionRepository


def _sample_doc_dict(**overrides) -> dict:
    data = {
        "source": "s3://project-storage/rag/document/20261205T120000_abcd1234/report.pdf",
        "filename": "report.pdf",
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "file_size_bytes": 4096,
        "storage_key": "rag/document/20261205T120000_abcd1234/report.pdf",
        "user_id": uuid4(),
    }
    data.update(overrides)
    return data


@pytest.fixture
def mock_db() -> MagicMock:
    session = MagicMock()
    session.add_all = MagicMock()
    session.flush = AsyncMock(return_value=None)
    session.commit = AsyncMock(return_value=None)
    session.rollback = AsyncMock(return_value=None)
    return session


@pytest.fixture
def repo(mock_db: MagicMock) -> IngestionRepository:
    return IngestionRepository(db=mock_db)


# =======================================================
# IngestionRepository.create_documents
# =======================================================


@pytest.mark.anyio
class TestCreateDocuments:
    async def test_happy_adds_documents_and_flushes_without_committing(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        payload = [
            _sample_doc_dict(
                filename="a.pdf",
                storage_key="rag/document/20261205T120000_11111111/a.pdf",
                source="s3://project-storage/rag/document/20261205T120000_11111111/a.pdf",
                file_size_bytes=1024,
            ),
            _sample_doc_dict(
                filename="b.md",
                file_type="md",
                mime_type="text/markdown",
                storage_key="rag/document/20261205T120000_22222222/b.md",
                source="s3://project-storage/rag/document/20261205T120000_22222222/b.md",
                file_size_bytes=512,
            ),
        ]

        created = await repo.create_documents(payload)

        assert len(created) == 2
        assert all(isinstance(doc, Document) for doc in created)
        assert created[0].filename == "a.pdf"
        assert created[0].file_type == "pdf"
        assert created[0].mime_type == "application/pdf"
        assert created[0].file_size_bytes == 1024
        assert created[0].storage_key == payload[0]["storage_key"]
        assert created[0].user_id == payload[0]["user_id"]
        assert created[1].filename == "b.md"
        assert created[1].file_type == "md"
        assert created[1].mime_type == "text/markdown"
        assert created[1].file_size_bytes == 512
        assert created[1].user_id == payload[1]["user_id"]

        mock_db.add_all.assert_called_once_with(created)
        mock_db.flush.assert_awaited_once()
        # Service layer owns transaction boundaries — repo must never commit or rollback
        mock_db.commit.assert_not_awaited()
        mock_db.rollback.assert_not_awaited()

    async def test_edge_empty_list_returns_empty_without_db_calls(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        created = await repo.create_documents([])

        assert created == []
        mock_db.add_all.assert_not_called()
        mock_db.flush.assert_not_awaited()
        mock_db.commit.assert_not_awaited()

    async def test_sad_flush_integrity_error_propagates_without_rollback(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        mock_db.flush.side_effect = IntegrityError(
            "INSERT INTO ingestion.documents", {}, Exception("duplicate key")
        )

        with pytest.raises(IntegrityError):
            await repo.create_documents([_sample_doc_dict()])

        mock_db.add_all.assert_called_once()
        mock_db.flush.assert_awaited_once()
        mock_db.commit.assert_not_awaited()
        mock_db.rollback.assert_not_awaited()


# =======================================================
# IngestionRepository.create_chunk_assets
# =======================================================


@pytest.mark.anyio
class TestCreateChunkAssets:
    async def test_happy_adds_chunk_assets_and_flushes_without_committing(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        doc_id = uuid4()
        user_id = uuid4()
        chunk_id = uuid4()
        payload = [
            {
                "document_id": doc_id,
                "user_id": user_id,
                "chunk_id": chunk_id,
                "asset_id": "report_abc123def456_001",
                "asset_type": AssetType.IMAGE,
                "storage_bucket": "project-storage",
                "storage_key": f"rag/assets/{doc_id}/report_abc123def456_001.png",
                "mime_type": "image/png",
                "file_size_bytes": 12345,
                "width": 320,
                "height": 240,
                "page": 7,
                "bbox": [320, 738, 571, 541],
                "vlm_description": "Fig. 8 heatmap description",
                "vlm_model": "gpt-4o-mini",
            }
        ]

        created = await repo.create_chunk_assets(payload)

        assert len(created) == 1
        assert isinstance(created[0], ChunkAsset)
        assert created[0].document_id == doc_id
        assert created[0].user_id == user_id
        assert created[0].chunk_id == chunk_id
        assert created[0].asset_id == "report_abc123def456_001"
        assert created[0].asset_type == AssetType.IMAGE
        assert created[0].storage_bucket == "project-storage"
        assert created[0].storage_key == f"rag/assets/{doc_id}/report_abc123def456_001.png"
        assert created[0].width == 320
        assert created[0].height == 240
        assert created[0].page == 7
        assert created[0].bbox == [320, 738, 571, 541]

        mock_db.add_all.assert_called_once_with(created)
        mock_db.flush.assert_awaited_once()
        mock_db.commit.assert_not_awaited()
        mock_db.rollback.assert_not_awaited()

    async def test_edge_empty_list_returns_empty_without_db_calls(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        created = await repo.create_chunk_assets([])

        assert created == []
        mock_db.add_all.assert_not_called()
        mock_db.flush.assert_not_awaited()
        mock_db.commit.assert_not_awaited()


# =======================================================
# IngestionRepository.create_tabular_tables
# =======================================================


@pytest.mark.anyio
class TestCreateTabularTables:
    async def test_happy_adds_tabular_tables_and_flushes_without_committing(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        doc_id = uuid4()
        user_id = uuid4()
        chunk_id = uuid4()
        payload = [
            {
                "document_id": doc_id,
                "user_id": user_id,
                "chunk_id": chunk_id,
                "sheet_name": "Transactions",
                "table_title": "Transactions",
                "duckdb_table_name": "workbook__transactions__abcdef123456",
                "row_count": 220,
                "column_count": 11,
                "columns_schema": [
                    {
                        "name": "transaction_id",
                        "original_name": "transaction_id",
                        "dtype": "object",
                        "nullable": False,
                    }
                ],
                "relationships_meta": {
                    "customer_id": {
                        "references_table": "workbook__customers__abcdef123456",
                        "references_sheet": "Customers",
                        "references_column": "customer_id",
                    }
                },
            }
        ]

        created = await repo.create_tabular_tables(payload)

        assert len(created) == 1
        assert isinstance(created[0], TabularTable)
        assert created[0].document_id == doc_id
        assert created[0].user_id == user_id
        assert created[0].chunk_id == chunk_id
        assert created[0].sheet_name == "Transactions"
        assert created[0].duckdb_table_name == "workbook__transactions__abcdef123456"
        assert created[0].row_count == 220
        assert created[0].column_count == 11
        assert created[0].columns_schema == payload[0]["columns_schema"]
        assert created[0].relationships_meta == payload[0]["relationships_meta"]

        mock_db.add_all.assert_called_once_with(created)
        mock_db.flush.assert_awaited_once()
        mock_db.commit.assert_not_awaited()
        mock_db.rollback.assert_not_awaited()

    async def test_edge_empty_list_returns_empty_without_db_calls(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        created = await repo.create_tabular_tables([])

        assert created == []
        mock_db.add_all.assert_not_called()
        mock_db.flush.assert_not_awaited()
        mock_db.commit.assert_not_awaited()


# =======================================================
# IngestionRepository.compare_hash_content
# =======================================================


@pytest.mark.anyio
class TestCompareHashContent:
    async def test_returns_existing_document_id_or_none(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        existing_id = uuid4()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.side_effect = [existing_id, None]
        mock_db.execute = AsyncMock(return_value=mock_result)

        found = await repo.compare_hash_content("abc123", "test_col")
        missing = await repo.compare_hash_content("xyz999", "test_col")

        assert found == existing_id
        assert missing is None
        assert mock_db.execute.await_count == 2
        mock_db.commit.assert_not_awaited()

    async def test_explicit_user_id_kwarg_sets_owner_across_repo_creates(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        explicit_uid = uuid4()
        doc_dict = _sample_doc_dict()
        doc_dict.pop("user_id")
        docs = await repo.create_documents([doc_dict], user_id=explicit_uid)
        assert docs[0].user_id == explicit_uid

        ingested = await repo.create_ingested_document(
            {
                "document_id": uuid4(),
                "collection_name": f"hybrid-agentic-rag_user_{explicit_uid}",
                "content_hash": "a" * 64,
            },
            user_id=explicit_uid,
        )
        assert ingested.user_id == explicit_uid

        assets = await repo.create_chunk_assets(
            [
                {
                    "document_id": uuid4(),
                    "chunk_id": uuid4(),
                    "asset_id": "a_001",
                    "storage_bucket": "b",
                    "storage_key": "k",
                }
            ],
            user_id=explicit_uid,
        )
        assert assets[0].user_id == explicit_uid

        tables = await repo.create_tabular_tables(
            [
                {
                    "document_id": uuid4(),
                    "duckdb_table_name": "tbl_1",
                }
            ],
            user_id=explicit_uid,
        )
        assert tables[0].user_id == explicit_uid
