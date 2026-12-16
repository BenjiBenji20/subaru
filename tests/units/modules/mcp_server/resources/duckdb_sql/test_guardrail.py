import pytest

from modules.mcp_server.resources.duckdb_sql import DuckDBSQLGuardrail, SQLValidationResult
from modules.mcp_server.exceptions import GuardrailError


@pytest.fixture
def guardrail() -> DuckDBSQLGuardrail:
    return DuckDBSQLGuardrail(dialect="duckdb", max_rows=50, max_query_length=500)


class TestDuckDBSQLGuardrail:
    def test_check_sql_allows_select_and_applies_ast_limit(
        self, guardrail: DuckDBSQLGuardrail
    ) -> None:
        result = guardrail.check_sql(
            "SELECT region, SUM(revenue) FROM sales GROUP BY region;"
        )
        assert isinstance(result, SQLValidationResult)
        assert result.allowed is True
        assert result.normalized_sql == (
            "SELECT region, SUM(revenue) FROM sales GROUP BY region LIMIT 50"
        )

    def test_preserves_select_when_existing_limit_within_cap(
        self, guardrail: DuckDBSQLGuardrail
    ) -> None:
        sql = "SELECT * FROM sales ORDER BY revenue DESC LIMIT 10"
        assert guardrail.validate_and_limit(sql) == sql

    def test_caps_existing_limit_exceeding_max_rows(
        self, guardrail: DuckDBSQLGuardrail
    ) -> None:
        result = guardrail.validate_and_limit("SELECT * FROM sales LIMIT 500")
        assert result == "SELECT * FROM sales LIMIT 50"

    def test_allows_with_cte_and_union_queries(
        self, guardrail: DuckDBSQLGuardrail
    ) -> None:
        cte = (
            "WITH totals AS (SELECT dept, SUM(cost) AS c FROM expenses GROUP BY dept) "
            "SELECT * FROM totals LIMIT 20"
        )
        assert guardrail.check_sql(cte).allowed is True

        union = "SELECT region FROM q1_sales UNION SELECT region FROM q2_sales"
        union_res = guardrail.check_sql(union)
        assert union_res.allowed is True
        assert union_res.normalized_sql is not None
        assert union_res.normalized_sql.endswith("LIMIT 50")

    def test_allows_forbidden_words_inside_string_literals(
        self, guardrail: DuckDBSQLGuardrail
    ) -> None:
        sql = "SELECT * FROM audit_log WHERE action = 'DELETE' AND note = 'DROP OFF' LIMIT 5"
        res = guardrail.check_sql(sql)
        assert res.allowed is True
        assert res.normalized_sql == sql

    def test_strips_harmless_comments_during_ast_normalization(
        self, guardrail: DuckDBSQLGuardrail
    ) -> None:
        res = guardrail.check_sql("SELECT region FROM sales -- top regions")
        assert res.allowed is True
        assert res.normalized_sql == "SELECT region FROM sales LIMIT 50"

    @pytest.mark.parametrize(
        "bad_sql",
        [
            None,
            "",
            "   ",
            ";",
            "-- only a comment",
            "DROP TABLE sales",
            "DELETE FROM sales WHERE id = 1",
            "INSERT INTO sales VALUES (1, 2)",
            "UPDATE sales SET revenue = 0 WHERE id = 1",
            "CREATE TABLE evil AS SELECT 1",
            "ALTER TABLE sales ADD COLUMN x INT",
            "TRUNCATE TABLE sales",
            "PRAGMA database_list",
            "COPY sales TO '/tmp/out.csv'",
            "ATTACH '/tmp/other.db' AS other",
            "SELECT * FROM sales; DROP TABLE sales",
            "SELECT 1; SELECT 2",
            "SELECT * FROM read_csv('/etc/passwd')",
            "SELECT * FROM read_csv_auto('/etc/passwd')",
            "SELECT * FROM read_parquet('https://evil.example/a.parquet')",
            "SELECT * FROM read_json('/tmp/a.json')",
            "SELECT * FROM glob('*')",
            "SELECT current_setting('memory_limit')",
            "SELECT * FROM '/etc/passwd'",
            "SELECT * FROM 'https://evil.example/data.parquet'",
            "SELECT * FROM 'sales.parquet'",
            "WITH x AS (SELECT 1) DELETE FROM sales",
            "SELECT * INTO new_table FROM sales",
            "SELECT FROM WHERE",
        ],
    )
    def test_rejects_unsafe_or_invalid_queries(
        self,
        guardrail: DuckDBSQLGuardrail,
        bad_sql: str | None,
    ) -> None:
        res = guardrail.check_sql(bad_sql)
        assert res.allowed is False
        assert res.normalized_sql is None
        assert res.notice

        with pytest.raises(GuardrailError):
            guardrail.validate_and_limit(bad_sql)

    def test_rejects_oversized_query(self, guardrail: DuckDBSQLGuardrail) -> None:
        long_sql = "SELECT " + ", ".join(f"col_{i}" for i in range(200)) + " FROM t"
        res = guardrail.check_sql(long_sql)
        assert res.allowed is False
        assert "maximum allowed length" in res.notice
