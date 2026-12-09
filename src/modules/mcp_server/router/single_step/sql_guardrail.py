import logging

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.router.single_step.schema import SQLValidationResult

logger = logging.getLogger(__name__)

# Allow-list: only read-only SELECT (including WITH CTEs) and set operations (UNION/INTERSECT/EXCEPT).
ALLOWED_TOP_LEVEL = (exp.Select, exp.SetOperation)

# Second line of defense: forbid write, DDL, session, and file-reader AST nodes anywhere in the tree.
FORBIDDEN_ANYWHERE = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.TruncateTable,
    exp.Copy,
    exp.Into,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Merge,
    exp.Set,
    exp.Grant,
    exp.Revoke,
    exp.LoadData,
    exp.Export,
    exp.ReadCSV,
    exp.ReadParquet,
)

# Block DuckDB external filesystem / network / secret table and scalar functions.
FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_ndjson_auto",
        "read_text",
        "read_blob",
        "read_xlsx",
        "parquet_scan",
        "csv_scan",
        "json_scan",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "glob",
        "httpfs",
        "duckdb_secrets",
        "which_secret",
        "current_setting",
        "set_setting",
        "getenv",
    }
)

_BLOCKED_TABLE_EXTENSIONS = (".csv", ".tsv", ".parquet", ".json", ".ndjson", ".xlsx", ".db", ".duckdb")


class DuckDBSQLGuardrail:
    """SQLGlot AST validator enforcing strictly read-only, row-capped DuckDB SQL queries."""

    def __init__(
        self,
        dialect: str = "duckdb",
        max_rows: int = 100,
        max_query_length: int = 4000,
    ):
        if max_rows < 1:
            raise ValueError("max_rows must be >= 1.")
        if max_query_length < 1:
            raise ValueError("max_query_length must be >= 1.")
        self.dialect = dialect
        self.max_rows = max_rows
        self.max_query_length = max_query_length

    @staticmethod
    def _reject(notice: str) -> SQLValidationResult:
        return SQLValidationResult(allowed=False, notice=notice)

    def check_sql(self, raw_sql: str | None = None) -> SQLValidationResult:
        """Parse and validate a single read-only DuckDB query via SQLGlot AST."""
        if raw_sql is None or not raw_sql.strip():
            return self._reject(
                "SQL query must not be empty. Provide a single read-only SELECT statement."
            )

        cleaned = raw_sql.strip()
        if len(cleaned) > self.max_query_length:
            return self._reject(
                f"SQL query exceeds maximum allowed length of {self.max_query_length} characters."
            )

        try:
            parsed = sqlglot.parse(cleaned, read=self.dialect)
        except SqlglotError as exc:
            logger.warning("DuckDB SQL rejected due to parse error: %s", exc)
            return self._reject(f"SQL syntax error: {exc}")

        statements = [stmt for stmt in parsed if stmt is not None]
        if not statements:
            return self._reject(
                "Query contains no SQL statement. Provide a read-only SELECT statement."
            )
        if len(statements) > 1:
            return self._reject("Only one SQL statement per call is allowed.")

        node = statements[0]

        if not isinstance(node, ALLOWED_TOP_LEVEL):
            return self._reject(
                "Only read-only SELECT (including WITH CTEs) and set-operation queries are allowed."
            )

        bad_node = node.find(*FORBIDDEN_ANYWHERE)
        if bad_node is not None:
            return self._reject(
                f"{type(bad_node).__name__.upper()} operations are not allowed."
            )

        for func in node.find_all(exp.Func):
            func_names = {
                (func.sql_name() or "").lower(),
                (getattr(func, "name", "") or "").lower(),
            }
            blocked = func_names & FORBIDDEN_FUNCTIONS
            if blocked:
                name = sorted(blocked)[0].upper()
                return self._reject(f"Function '{name}' is not allowed in read-only queries.")

        for table in node.find_all(exp.Table):
            table_name = (table.name or "").strip().lower()
            if (
                "/" in table_name
                or "\\" in table_name
                or "://" in table_name
                or table_name.endswith(_BLOCKED_TABLE_EXTENSIONS)
            ):
                return self._reject(
                    "Direct filesystem or URL table paths are not allowed. Query ingested tables only."
                )

        capped_node = self._apply_row_limit(node)
        return SQLValidationResult(
            allowed=True,
            notice="This SQL query is allowed.",
            normalized_sql=capped_node.sql(dialect=self.dialect, comments=False),
        )

    def validate_and_limit(self, sql: str | None) -> str:
        """Validate `sql` and return normalized, row-capped DuckDB SQL or raise GuardrailError."""
        result = self.check_sql(sql)
        if not result.allowed or not result.normalized_sql:
            raise GuardrailError(result.notice)
        return result.normalized_sql

    def _apply_row_limit(self, node: exp.Expression) -> exp.Expression:
        """Preserve top-level LIMIT if <= max_rows; otherwise enforce LIMIT max_rows on the AST."""
        existing_limit = node.args.get("limit")
        if isinstance(existing_limit, exp.Limit):
            limit_expr = existing_limit.expression
            if isinstance(limit_expr, exp.Literal) and not limit_expr.is_string:
                try:
                    limit_val = int(limit_expr.this)
                except (TypeError, ValueError):
                    limit_val = None
                if limit_val is not None and 0 <= limit_val <= self.max_rows:
                    return node

        return node.limit(self.max_rows)
