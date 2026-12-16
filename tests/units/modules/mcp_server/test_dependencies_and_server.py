from unittest.mock import AsyncMock
from uuid import uuid4

import duckdb
import pytest
from fastmcp import Client, FastMCP
from fastmcp.dependencies import Depends, Shared

import modules.mcp_server.dependencies as deps
from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.resources.duckdb_sql import DuckDBSQLGuardrail
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import create_mcp_server, mcp_http_app, rag_mcp


class TestDependencies:
    @pytest.mark.anyio
    async def test_get_db_session_raises_when_uninitialized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(deps, "postgres_session", lambda: None)
        with pytest.raises(RuntimeError, match="PostgreSQL session factory"):
            async with deps.get_db_session():
                pass

    @pytest.mark.anyio
    async def test_get_db_session_rolls_back_on_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_session = AsyncMock()

        class FakeSessionCtx:
            async def __aenter__(self):
                return fake_session

            async def __aexit__(self, exc_type, exc, tb):
                return False

        monkeypatch.setattr(deps, "postgres_session", lambda: FakeSessionCtx)

        with pytest.raises(ValueError, match="query boom"):
            async with deps.get_db_session() as session:
                assert session is fake_session
                raise ValueError("query boom")

        fake_session.rollback.assert_awaited_once()

    @pytest.mark.anyio
    async def test_get_duckdb_conn_provides_readonly_cursor_from_singleton(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        mock_duckdb_client.execute("CREATE TABLE items (id INT, name VARCHAR)")
        mock_duckdb_client.execute("INSERT INTO items VALUES (1, 'alpha')")

        async with deps.get_duckdb_conn() as cursor:
            rows = cursor.execute("SELECT id, name FROM items").fetchall()
            assert rows == [(1, "alpha")]
            # Verify engine-level read-only transaction enforcement
            with pytest.raises(duckdb.TransactionException):
                cursor.execute("INSERT INTO items VALUES (2, 'beta')")

    @pytest.mark.anyio
    async def test_get_duckdb_conn_raises_when_uninitialized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(deps, "duckdb_client", lambda: None)
        with pytest.raises(RuntimeError, match="DuckDB client is not initialized"):
            async with deps.get_duckdb_conn():
                pass

    @pytest.mark.anyio
    async def test_uninitialized_redis_and_qdrant_raise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(deps, "redis_client", lambda: None)
        monkeypatch.setattr(deps, "qdrant_client", lambda: None)

        with pytest.raises(RuntimeError, match="Redis client"):
            async with deps.get_redis_client():
                pass
        with pytest.raises(RuntimeError, match="Qdrant client"):
            async with deps.get_qdrant_client():
                pass


class TestFastMCPServerAndDI:
    def test_root_server_and_http_app_exist(self) -> None:
        assert isinstance(rag_mcp, FastMCP)
        assert mcp_http_app is not None
        assert hasattr(mcp_http_app, "lifespan")

    @pytest.mark.anyio
    async def test_fastapi_style_depends_shared_and_scope_work_in_process(self) -> None:
        """Verify Depends (per-call), Shared (singleton), and ToolRequestScope resolve in FastMCP."""
        server = create_mcp_server(name="test-di-mcp")
        shared_ids: list[int] = []
        repo_ids: list[int] = []

        class FakeRepo:
            def __init__(
                self,
                scope: ToolRequestScope | None = Depends(deps.get_tool_request_scope),
            ):
                self.scope = scope

        class FakeService:
            def __init__(
                self,
                repo: FakeRepo = Depends(FakeRepo),
                guardrail: DuckDBSQLGuardrail = Shared(deps.get_sql_guardrail),
            ):
                self.repo = repo
                self.guardrail = guardrail

        @server.tool(name="ping_di", tags={"single_step"})
        async def ping_di_tool(
            sql: str,
            service: FakeService = Depends(FakeService),
        ) -> dict[str, str]:
            shared_ids.append(id(service.guardrail))
            repo_ids.append(id(service.repo))
            safe_sql = service.guardrail.validate_and_limit(sql)
            return {
                "safe_sql": safe_sql,
                "thread_id": service.repo.scope.thread_id if service.repo.scope else "none",
            }

        async with Client(server) as client:
            tools = await client.list_tools()
            assert [t.name for t in tools] == ["ping_di"]

            with tool_request_scope(
                ToolRequestScope(user_id=uuid4(), thread_id="thread-42")
            ):
                res1 = await client.call_tool("ping_di", {"sql": "SELECT 1 LIMIT 1"})
                res2 = await client.call_tool("ping_di", {"sql": "SELECT 2 LIMIT 1"})

        assert res1.data == {"safe_sql": "SELECT 1 LIMIT 1", "thread_id": "thread-42"}
        assert res2.data == {"safe_sql": "SELECT 2 LIMIT 1", "thread_id": "thread-42"}
        # Shared guardrail is created once and reused; Depends repo is created fresh per call.
        assert shared_ids[0] == shared_ids[1]
        assert repo_ids[0] != repo_ids[1]
