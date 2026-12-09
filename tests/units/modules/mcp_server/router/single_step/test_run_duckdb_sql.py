from datetime import date, datetime
from decimal import Decimal
from uuid import uuid4

import duckdb
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.router.single_step import (
    DuckDBQueryResponse,
    DuckDBSQLGuardrail,
    SingleStepRepository,
    SingleStepService,
)
from modules.mcp_server.server import rag_mcp


def _seed_sales_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE regional_sales (
            region VARCHAR,
            revenue DECIMAL(12, 2),
            sale_date DATE,
            recorded_at TIMESTAMP,
            record_id UUID,
            raw_note BLOB
        )
        """
    )
    conn.execute(
        "INSERT INTO regional_sales VALUES (?, ?, ?, ?, ?, ?)",
        [
            "APAC",
            Decimal("1250.50"),
            date(2026, 3, 15),
            datetime(2026, 3, 15, 9, 30, 0),
            uuid4(),
            b"ok-bytes",
        ],
    )
    conn.execute(
        "INSERT INTO regional_sales VALUES (?, ?, ?, ?, ?, ?)",
        [
            "EMEA",
            Decimal("849.50"),
            date(2026, 3, 16),
            datetime(2026, 3, 16, 14, 0, 0),
            uuid4(),
            b"emea-bytes",
        ],
    )


class TestSingleStepRepositoryDuckDB:
    def test_execute_query_serializes_duckdb_types(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        _seed_sales_table(mock_duckdb_client)
        cursor = mock_duckdb_client.cursor()
        try:
            repo = SingleStepRepository(duckdb_cursor=cursor)
            cols, rows = repo.execute_duckdb_query(
                "SELECT region, revenue, sale_date, recorded_at, record_id, raw_note "
                "FROM regional_sales ORDER BY region"
            )
        finally:
            cursor.close()

        assert cols == [
            "region",
            "revenue",
            "sale_date",
            "recorded_at",
            "record_id",
            "raw_note",
        ]
        assert len(rows) == 2
        apac = rows[0]
        assert apac["region"] == "APAC"
        assert apac["revenue"] == pytest.approx(1250.50)
        assert isinstance(apac["revenue"], float)
        assert apac["sale_date"] == "2026-03-15"
        assert apac["recorded_at"] == "2026-03-15T09:30:00"
        assert isinstance(apac["record_id"], str)
        assert apac["raw_note"] == "ok-bytes"

    def test_execute_query_empty_result_preserves_columns(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        _seed_sales_table(mock_duckdb_client)
        cursor = mock_duckdb_client.cursor()
        try:
            repo = SingleStepRepository(duckdb_cursor=cursor)
            cols, rows = repo.execute_duckdb_query(
                "SELECT region, revenue FROM regional_sales WHERE region = 'LATAM'"
            )
        finally:
            cursor.close()

        assert cols == ["region", "revenue"]
        assert rows == []


@pytest.mark.anyio
class TestSingleStepServiceDuckDB:
    async def test_run_duckdb_sql_aggregation_happy_path(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        _seed_sales_table(mock_duckdb_client)
        cursor = mock_duckdb_client.cursor()
        try:
            service = SingleStepService(
                repo=SingleStepRepository(duckdb_cursor=cursor),
                sql_guardrail=DuckDBSQLGuardrail(max_rows=50),
            )
            res = await service.run_duckdb_sql(
                "SELECT SUM(revenue) AS total_revenue, COUNT(*) AS deals FROM regional_sales"
            )
        finally:
            cursor.close()

        assert isinstance(res, DuckDBQueryResponse)
        assert res.columns == ["total_revenue", "deals"]
        assert res.row_count == 1
        assert res.truncated is False
        assert res.rows[0]["total_revenue"] == pytest.approx(2100.0)
        assert res.rows[0]["deals"] == 2
        assert "LIMIT 50" in res.executed_sql

    async def test_run_duckdb_sql_marks_truncated_at_max_rows(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        _seed_sales_table(mock_duckdb_client)
        cursor = mock_duckdb_client.cursor()
        try:
            service = SingleStepService(
                repo=SingleStepRepository(duckdb_cursor=cursor),
                sql_guardrail=DuckDBSQLGuardrail(max_rows=1),
            )
            res = await service.run_duckdb_sql(
                "SELECT region FROM regional_sales ORDER BY region"
            )
        finally:
            cursor.close()

        assert res.row_count == 1
        assert res.truncated is True
        assert res.rows == [{"region": "APAC"}]

    async def test_run_duckdb_sql_rejects_unsafe_sql(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        _seed_sales_table(mock_duckdb_client)
        cursor = mock_duckdb_client.cursor()
        try:
            service = SingleStepService(
                repo=SingleStepRepository(duckdb_cursor=cursor),
                sql_guardrail=DuckDBSQLGuardrail(),
            )
            with pytest.raises(GuardrailError):
                await service.run_duckdb_sql("DROP TABLE regional_sales")
        finally:
            cursor.close()

        # Table must remain untouched
        assert mock_duckdb_client.execute("SELECT COUNT(*) FROM regional_sales").fetchone() == (2,)

    async def test_run_duckdb_sql_wraps_duckdb_execution_error(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        cursor = mock_duckdb_client.cursor()
        try:
            service = SingleStepService(
                repo=SingleStepRepository(duckdb_cursor=cursor),
                sql_guardrail=DuckDBSQLGuardrail(),
            )
            with pytest.raises(ValueError, match="DuckDB query failed"):
                await service.run_duckdb_sql("SELECT * FROM missing_table")
        finally:
            cursor.close()


@pytest.mark.anyio
class TestRunDuckDBSQLMCPTool:
    async def test_tool_is_mounted_on_rag_mcp_with_route_agnostic_metadata(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        async with Client(rag_mcp) as client:
            tools = await client.list_tools()

        tool_by_name = {t.name: t for t in tools}
        assert "run_duckdb_sql" in tool_by_name
        tool = tool_by_name["run_duckdb_sql"]
        assert tool.description
        assert "single_step" not in tool.description.lower()
        assert "singlestep" not in tool.description.lower()
        assert tool.output_schema is not None
        tags = set((tool.meta or {}).get("fastmcp", {}).get("tags", []))
        assert {"single_step", "multi_step", "agentic"}.issubset(tags)

    async def test_tool_executes_end_to_end_via_fastmcp_di(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        _seed_sales_table(mock_duckdb_client)

        async with Client(rag_mcp) as client:
            result = await client.call_tool(
                "run_duckdb_sql",
                {
                    "sql": "SELECT region, revenue FROM regional_sales ORDER BY revenue DESC LIMIT 1"
                },
            )

        parsed = DuckDBQueryResponse.model_validate(result.structured_content)
        assert parsed.columns == ["region", "revenue"]
        assert parsed.row_count == 1
        assert parsed.truncated is False
        assert parsed.rows == [{"region": "APAC", "revenue": 1250.5}]
        assert result.data.columns == ["region", "revenue"]
        assert result.data.row_count == 1

    async def test_tool_blocks_write_query_via_guardrail_and_readonly_tx(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        _seed_sales_table(mock_duckdb_client)

        async with Client(rag_mcp) as client:
            with pytest.raises(ToolError, match="read-only|Forbidden|SELECT"):
                await client.call_tool(
                    "run_duckdb_sql",
                    {"sql": "DELETE FROM regional_sales"},
                )

        assert mock_duckdb_client.execute("SELECT COUNT(*) FROM regional_sales").fetchone() == (2,)
