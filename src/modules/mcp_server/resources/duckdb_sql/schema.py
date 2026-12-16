from typing import Any

from pydantic import BaseModel, Field


class SQLValidationResult(BaseModel):
    """Structured result from SQLGlot AST validation of a read-only SQL query."""

    allowed: bool = Field(
        default=False,
        description="True when the SQL query passed all read-only AST and safety checks.",
    )
    notice: str = Field(
        description="Human- and LLM-readable message explaining approval or rejection.",
    )
    normalized_sql: str | None = Field(
        default=None,
        description="Normalized, row-capped SQL emitted from the AST when allowed.",
    )


class DuckDBQueryResponse(BaseModel):
    """Structured result of a read-only DuckDB SQL query."""

    columns: list[str] = Field(
        default_factory=list,
        description="Ordered column names returned by the query.",
    )
    rows: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Query result rows mapped as column name to JSON-safe value.",
    )
    row_count: int = Field(
        default=0,
        ge=0,
        description="Total number of rows returned.",
    )
    truncated: bool = Field(
        default=False,
        description="True when the result set hit the configured maximum row cap.",
    )
    executed_sql: str = Field(
        description="Validated read-only SQL statement executed against DuckDB.",
    )
