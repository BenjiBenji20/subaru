from datetime import date, datetime, time
from decimal import Decimal
from typing import Any
from uuid import UUID

import duckdb


def _serialize_cell(value: Any) -> Any:
    """Convert non-JSON-native DuckDB cell values into JSON-safe primitives."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return value


class DuckDBSQLRepository:
    """Read-only DuckDB query execution access layer."""

    def __init__(
        self,
        duckdb_cursor: duckdb.DuckDBPyConnection | None = None,
    ):
        self._duckdb_cursor = duckdb_cursor

    def execute_duckdb_query(
        self,
        sql: str,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Execute a validated read-only SQL query on the scoped DuckDB cursor."""
        if self._duckdb_cursor is None:
            raise RuntimeError("DuckDB cursor was not provided to DuckDBSQLRepository.")

        relation = self._duckdb_cursor.execute(sql)
        description = relation.description or []
        columns = [col[0] for col in description]
        raw_rows = relation.fetchall()
        rows = [
            {col: _serialize_cell(val) for col, val in zip(columns, row)}
            for row in raw_rows
        ]
        return columns, rows
