from typing import Annotated

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from modules.mcp_server.resources.duckdb_sql.schema import DuckDBQueryResponse
from modules.mcp_server.resources.duckdb_sql.service import (
    DuckDBSQLService,
    get_duckdb_service,
)

duckdb_sql_mcp = FastMCP("duckdb-sql-tools")


@duckdb_sql_mcp.tool(
    version="0.1",
    title="Run Read-Only DuckDB SQL",
    name="run_duckdb_sql",
    description=(
        "Execute a read-only DuckDB SELECT or WITH SQL query against ingested Excel, CSV, "
        "and spreadsheet tables for exact numeric aggregations, sums, averages, counts, "
        "grouping, filtering, joins, and quantitative comparisons."
    ),
    output_schema=DuckDBQueryResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def run_duckdb_sql_tool(
    sql: Annotated[
        str,
        Field(
            description=(
                "Read-only DuckDB SELECT or WITH query using exact ingested table "
                "and column names."
            )
        ),
    ],
    service: DuckDBSQLService = Depends(get_duckdb_service),
) -> DuckDBQueryResponse:
    return await service.run_duckdb_sql(sql)
