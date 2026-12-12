from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from database.s3_service import S3StorageService
from modules.rag.chunkings.schema import AssetMetadata, TabularTableMeta
from modules.rag.ingestion_pipeline.model import TabularTable
from modules.rag.retriever.asset_hydrator import AssetHydrator
from modules.rag.retrieval_pipeline.repository import RetrieverRepository
from modules.rag.retriever.schema import RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def make_chunk(
    *,
    document_id: UUID | None = None,
    chunk_type: str = "text",
    content: str = "Sample body",
    asset_id: str | None = None,
    asset_key: str | None = None,
) -> RetrievedChunk:
    asset = (
        AssetMetadata(
            bbox=[1, 2, 3, 4],
            asset_id=asset_id or "doc_abc123def456_001",
            asset_key=asset_key,
        )
        if asset_id is not None or asset_key is not None
        else None
    )
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=document_id or uuid4(),
        score=0.85,
        chunk_type=chunk_type,
        content=content,
        source="s3://bucket/rag/document/sample.pdf",
        page=1,
        path="Section",
        asset_metadata=asset,
    )


def make_tabular_row(
    *,
    document_id: UUID,
    duckdb_table_name: str,
    sheet_name: str = "Transactions",
    row_count: int = 220,
    column_count: int = 11,
) -> TabularTable:
    return TabularTable(
        id=uuid4(),
        document_id=document_id,
        chunk_id=uuid4(),
        sheet_name=sheet_name,
        table_title=sheet_name,
        duckdb_table_name=duckdb_table_name,
        row_count=row_count,
        column_count=column_count,
        columns_schema=[
            {
                "name": "transaction_id",
                "original_name": "transaction_id",
                "dtype": "object",
                "nullable": False,
            }
        ],
        relationships_meta={
            "customer_id": {
                "references_table": "workbook__customers__abc123def456",
                "references_sheet": "Customers",
                "references_column": "customer_id",
            }
        },
    )


@pytest.fixture
def mock_repo() -> MagicMock:
    repo = MagicMock(spec=RetrieverRepository)
    repo.get_tabular_tables_by_names = AsyncMock(return_value=[])
    return repo


@pytest.fixture
def mock_s3() -> MagicMock:
    s3 = MagicMock(spec=S3StorageService)
    s3.generate_download_url = AsyncMock(
        side_effect=lambda object_key, expires_in=3600: (
            f"https://s3.example.test/{object_key}?expires={expires_in}"
        )
    )
    return s3


# ---------------------------------------------------------------------------
# RetrieverRepository
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestRetrieverRepository:
    async def test_happy_fetches_tabular_tables_by_names_and_doc_ids(self) -> None:
        doc_id = uuid4()
        row = make_tabular_row(
            document_id=doc_id,
            duckdb_table_name="sales__transactions__abc123def456",
        )
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [row]
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        mock_db = MagicMock()
        mock_db.execute = AsyncMock(return_value=mock_result)

        repo = RetrieverRepository(db=mock_db)
        rows = await repo.get_tabular_tables_by_names(
            table_names=["sales__transactions__abc123def456"],
            document_ids=[doc_id],
        )

        assert rows == [row]
        mock_db.execute.assert_awaited_once()

    async def test_edge_empty_table_names_skips_db_query(self) -> None:
        mock_db = MagicMock()
        mock_db.execute = AsyncMock()

        repo = RetrieverRepository(db=mock_db)
        assert await repo.get_tabular_tables_by_names([]) == []
        mock_db.execute.assert_not_awaited()


# ---------------------------------------------------------------------------
# AssetHydrator
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestAssetHydrator:
    async def test_happy_hydrates_image_urls_and_deduped_tabular_schemas_in_one_batch(
        self, mock_repo: MagicMock, mock_s3: MagicMock
    ) -> None:
        pdf_doc_id = uuid4()
        xlsx_doc_id = uuid4()
        table_name = "workbook__transactions__abc123def456"
        object_key = f"rag/assets/{pdf_doc_id}/paper_abc123def456_001.png"

        text_chunk = make_chunk(chunk_type="text", content="Plain intro text")
        img_chunk = make_chunk(
            document_id=pdf_doc_id,
            chunk_type="image",
            content="Fig. 8 heatmap",
            asset_key=f"s3://hybrid-agentic-rag/{object_key}",
        )
        tbl_part1 = make_chunk(
            document_id=xlsx_doc_id,
            chunk_type="table",
            content="Part 1/2 rows",
            asset_key=f"duckdb://tabular_store.duckdb#{table_name}",
        )
        tbl_part2 = make_chunk(
            document_id=xlsx_doc_id,
            chunk_type="table",
            content="Part 2/2 rows",
            asset_key=f"duckdb://tabular_store.duckdb#{table_name}",
        )

        db_row = make_tabular_row(document_id=xlsx_doc_id, duckdb_table_name=table_name)
        mock_repo.get_tabular_tables_by_names.return_value = [db_row]

        hydrator = AssetHydrator(retriever_repo=mock_repo, s3=mock_s3, url_expires_in=900)
        results = await hydrator.hydrate([text_chunk, img_chunk, tbl_part1, tbl_part2])

        assert len(results) == 4
        # Plain text untouched
        assert results[0].image_url is None
        assert results[0].tabular_schema is None
        # Image signed with stripped object_key & configured TTL; original chunk unmutated
        assert results[1].image_url == f"https://s3.example.test/{object_key}?expires=900"
        assert results[1].tabular_schema is None
        assert img_chunk.image_url is None
        mock_s3.generate_download_url.assert_awaited_once_with(
            object_key=object_key, expires_in=900
        )

        # Both table chunks share one deduplicated DB query and receive TabularTableMeta
        mock_repo.get_tabular_tables_by_names.assert_awaited_once_with(
            table_names=[table_name],
            document_ids=[xlsx_doc_id],
        )
        for res in (results[2], results[3]):
            assert isinstance(res.tabular_schema, TabularTableMeta)
            assert res.tabular_schema.duckdb_table_name == table_name
            assert res.tabular_schema.sheet_name == "Transactions"
            assert res.tabular_schema.row_count == 220
            assert res.tabular_schema.column_count == 11
            assert res.tabular_schema.columns_schema == db_row.columns_schema
            assert res.tabular_schema.relationships_meta == db_row.relationships_meta
            assert res.image_url is None

    async def test_edge_empty_or_plain_text_chunks_make_zero_s3_or_db_calls(
        self, mock_repo: MagicMock, mock_s3: MagicMock
    ) -> None:
        hydrator = AssetHydrator(retriever_repo=mock_repo, s3=mock_s3)

        assert await hydrator.hydrate([]) == []

        c1 = make_chunk(chunk_type="text")
        c2 = make_chunk(chunk_type="code")
        res = await hydrator.hydrate([c1, c2])
        assert [r.chunk_id for r in res] == [c1.chunk_id, c2.chunk_id]
        mock_s3.generate_download_url.assert_not_awaited()
        mock_repo.get_tabular_tables_by_names.assert_not_awaited()

    async def test_edge_without_repo_still_signs_images_and_skips_tabular_db(
        self, mock_s3: MagicMock
    ) -> None:
        img = make_chunk(
            chunk_type="image",
            asset_key="s3://bucket/rag/assets/doc/img_001.png",
        )
        tbl = make_chunk(
            chunk_type="table",
            asset_key="duckdb://tabular_store.duckdb#sales__abc",
        )

        hydrator = AssetHydrator(retriever_repo=None, s3=mock_s3)
        res = await hydrator.hydrate([img, tbl])

        assert res[0].image_url == "https://s3.example.test/rag/assets/doc/img_001.png?expires=3600"
        assert res[1].tabular_schema is None

    async def test_edge_malformed_asset_keys_are_ignored_safely(
        self, mock_repo: MagicMock, mock_s3: MagicMock
    ) -> None:
        chunks = [
            make_chunk(chunk_type="image", asset_key="s3://bucket-without-key"),
            make_chunk(chunk_type="image", asset_key="s3://bucket/"),
            make_chunk(chunk_type="table", asset_key="duckdb://tabular_store.duckdb#"),
            make_chunk(chunk_type="table", asset_key="duckdb://tabular_store.duckdb"),
            make_chunk(chunk_type="image", asset_key="https://external.example/pic.png"),
        ]

        hydrator = AssetHydrator(retriever_repo=mock_repo, s3=mock_s3)
        res = await hydrator.hydrate(chunks)

        assert all(r.image_url is None and r.tabular_schema is None for r in res)
        mock_s3.generate_download_url.assert_not_awaited()
        mock_repo.get_tabular_tables_by_names.assert_not_awaited()

    async def test_sad_s3_and_postgres_errors_degrade_gracefully_without_failing_batch(
        self, mock_repo: MagicMock, mock_s3: MagicMock
    ) -> None:
        doc_id = uuid4()
        table_name = "sheet__t1__111111111111"
        img_fail = make_chunk(
            chunk_type="image",
            asset_key="s3://bucket/rag/assets/bad.png",
        )
        img_ok = make_chunk(
            chunk_type="image",
            asset_key="s3://bucket/rag/assets/good.png",
        )
        tbl = make_chunk(
            document_id=doc_id,
            chunk_type="table",
            asset_key=f"duckdb://tabular_store.duckdb#{table_name}",
        )

        async def _flaky_sign(object_key: str, expires_in: int = 3600) -> str:
            if "bad.png" in object_key:
                raise RuntimeError("S3 unavailable")
            return f"https://s3.example.test/{object_key}"

        mock_s3.generate_download_url.side_effect = _flaky_sign
        mock_repo.get_tabular_tables_by_names.side_effect = RuntimeError("DB down")

        hydrator = AssetHydrator(retriever_repo=mock_repo, s3=mock_s3)
        res = await hydrator.hydrate([img_fail, img_ok, tbl])

        assert res[0].image_url is None
        assert res[1].image_url == "https://s3.example.test/rag/assets/good.png"
        assert res[2].tabular_schema is None

    async def test_happy_hydrates_logical_duckdb_and_s3_parquet_tabular_asset_keys(
        self, mock_repo: MagicMock, mock_s3: MagicMock
    ) -> None:
        doc_id = uuid4()
        t1 = "sales__summary__111111111111"
        t2 = "orders__lines__222222222222"
        c1 = make_chunk(
            document_id=doc_id,
            chunk_type="table",
            asset_key=f"duckdb://default#{t1}",
        )
        c2 = make_chunk(
            document_id=doc_id,
            chunk_type="table",
            asset_key=f"s3://project-storage/rag/tabular/{t2}.parquet#{t2}",
        )
        mock_repo.get_tabular_tables_by_names.return_value = [
            make_tabular_row(document_id=doc_id, duckdb_table_name=t1),
            make_tabular_row(document_id=doc_id, duckdb_table_name=t2),
        ]

        hydrator = AssetHydrator(retriever_repo=mock_repo, s3=mock_s3)
        res = await hydrator.hydrate([c1, c2])

        assert res[0].tabular_schema is not None
        assert res[0].tabular_schema.duckdb_table_name == t1
        assert res[1].tabular_schema is not None
        assert res[1].tabular_schema.duckdb_table_name == t2
        mock_s3.generate_download_url.assert_not_awaited()
