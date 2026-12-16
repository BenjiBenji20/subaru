import asyncio

import duckdb
from fastmcp.dependencies import Depends, Shared
from loguru import logger

from modules.mcp_server.dependencies import (
    get_duckdb_conn,
    get_sql_guardrail,
)
from modules.mcp_server.resources.duckdb_sql.guardrail import DuckDBSQLGuardrail
from modules.mcp_server.resources.duckdb_sql.repository import DuckDBSQLRepository
from modules.mcp_server.resources.duckdb_sql.schema import DuckDBQueryResponse
from modules.mcp_server.exceptions import GuardrailError


class DuckDBSQLService:
    """Business logic and guardrail enforcement layer for read-only DuckDB SQL queries."""

    def __init__(
        self,
        repo: DuckDBSQLRepository,
        sql_guardrail: DuckDBSQLGuardrail | None = None,
    ):
        self._repo = repo
        self._sql_guardrail = sql_guardrail

    async def run_duckdb_sql(self, sql: str) -> DuckDBQueryResponse:
        """Validate read-only SQL via SQLGlot AST, execute in a worker thread, and return rows."""
        guardrail = self._sql_guardrail or DuckDBSQLGuardrail()
        validation = guardrail.check_sql(sql)
        if not validation.allowed or not validation.normalized_sql:
            raise GuardrailError(validation.notice)

        safe_sql = validation.normalized_sql

        try:
            columns, rows = await asyncio.to_thread(
                self._repo.execute_duckdb_query, safe_sql
            )
        except duckdb.Error as exc:
            logger.warning(
                "DuckDB SQL execution failed (%s: %s).",
                type(exc).__name__,
                exc,
            )
            raise ValueError(f"DuckDB query failed: {exc}") from exc

        return DuckDBQueryResponse(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=len(rows) >= guardrail.max_rows,
            executed_sql=safe_sql,
        )


def get_duckdb_service(
    duckdb_cursor: duckdb.DuckDBPyConnection = Depends(get_duckdb_conn),
    sql_guardrail: DuckDBSQLGuardrail = Shared(get_sql_guardrail),
) -> DuckDBSQLService:
    """DI provider wiring DuckDBSQLService for read-only DuckDB SQL queries."""
    repo = DuckDBSQLRepository(duckdb_cursor=duckdb_cursor)
    return DuckDBSQLService(repo=repo, sql_guardrail=sql_guardrail)
