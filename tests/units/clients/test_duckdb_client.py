from pathlib import Path

import duckdb
import pytest

import clients.duckdb_client as duckdb_mod
from clients.duckdb_client import (
    close_duckdb_connection,
    duckdb_client,
    init_duckdb_client,
)


@pytest.mark.anyio
class TestMockedDuckDBClient:
    async def test_fixture_replaces_duckdb_singleton(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        assert duckdb_client() is mock_duckdb_client

    async def test_fixture_supports_isolated_queries_and_readonly_cursors(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        conn = duckdb_client()
        assert conn is not None

        conn.execute("CREATE TABLE sales (region VARCHAR, revenue DOUBLE)")
        conn.execute("INSERT INTO sales VALUES ('APAC', 120.5), ('EMEA', 89.5)")

        cursor = conn.cursor()
        try:
            cursor.execute("BEGIN TRANSACTION READ ONLY")
            assert cursor.execute(
                "SELECT region, revenue FROM sales ORDER BY revenue DESC"
            ).fetchall() == [("APAC", 120.5), ("EMEA", 89.5)]
            with pytest.raises(duckdb.TransactionException):
                cursor.execute("INSERT INTO sales VALUES ('NA', 50.0)")
        finally:
            cursor.execute("ROLLBACK")
            cursor.close()


@pytest.mark.anyio
class TestDuckDBClientLifecycle:
    async def test_init_query_and_close_singleton(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_file = tmp_path / "nested" / "tabular.duckdb"
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_NAME", str(db_file))
        monkeypatch.setattr(duckdb_mod, "_duckdb_conn", None)

        await init_duckdb_client()
        try:
            conn = duckdb_client()
            assert conn is not None
            assert db_file.exists()
            assert conn.execute("SELECT 42").fetchone() == (42,)
        finally:
            await close_duckdb_connection()

        assert duckdb_client() is None

    async def test_reinit_closes_previous_connection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_file = tmp_path / "tabular.duckdb"
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_NAME", str(db_file))
        monkeypatch.setattr(duckdb_mod, "_duckdb_conn", None)

        await init_duckdb_client()
        first = duckdb_client()
        await init_duckdb_client()
        second = duckdb_client()

        try:
            assert first is not None
            assert second is not None
            assert second is not first
        finally:
            await close_duckdb_connection()

    async def test_init_failure_cleans_up_singleton(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class BrokenConn:
            def __init__(self) -> None:
                self.closed = False

            def execute(self, sql: str):
                raise RuntimeError("corrupt db")

            def close(self) -> None:
                self.closed = True

        broken = BrokenConn()
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_NAME", str(tmp_path / "bad.duckdb"))
        monkeypatch.setattr(duckdb_mod, "_duckdb_conn", None)
        monkeypatch.setattr(duckdb_mod.duckdb, "connect", lambda _: broken)

        with pytest.raises(RuntimeError, match="corrupt db"):
            await init_duckdb_client()

        assert broken.closed is True
        assert duckdb_client() is None

    async def test_write_cursor_reuses_singleton_without_reopening_file_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_file = tmp_path / "shared.duckdb"
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_BACKEND", "local")
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_NAME", str(db_file))
        monkeypatch.setattr(duckdb_mod, "_duckdb_conn", None)
        monkeypatch.setattr(duckdb_mod, "_duckdb_target", None)

        await init_duckdb_client()
        try:
            # Ensure duckdb.connect is NOT called when writing to the active singleton file
            def _forbid_second_connect(*args, **kwargs):
                raise AssertionError("Must reuse singleton connection instead of opening a second lock")

            monkeypatch.setattr(duckdb_mod.duckdb, "connect", _forbid_second_connect)
            with duckdb_mod.duckdb_write_cursor(db_file) as cur:
                cur.execute("CREATE TABLE metrics (k VARCHAR, v INT)")
                cur.execute("INSERT INTO metrics VALUES ('ok', 7)")

            assert duckdb_client().execute("SELECT k, v FROM metrics").fetchall() == [
                ("ok", 7)
            ]
        finally:
            await close_duckdb_connection()

    async def test_init_supports_s3_parquet_and_motherduck_backends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic import SecretStr

        # s3_parquet backend opens in-memory coordinator
        monkeypatch.setattr(duckdb_mod, "_duckdb_conn", None)
        monkeypatch.setattr(duckdb_mod, "_duckdb_target", None)
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_BACKEND", "s3_parquet")
        monkeypatch.setattr(duckdb_mod, "_configure_s3_httpfs", lambda _conn: None)

        await init_duckdb_client()
        try:
            assert duckdb_client() is not None
            assert duckdb_mod._duckdb_target == "s3_parquet"
        finally:
            await close_duckdb_connection()

        # motherduck backend prefixes md: and passes motherduck_token config
        recorded: list[tuple[tuple, dict]] = []
        fake_md_conn = duckdb.connect(":memory:")

        def _fake_connect(*args, **kwargs):
            recorded.append((args, kwargs))
            return fake_md_conn

        monkeypatch.setattr(duckdb_mod.duckdb, "connect", _fake_connect)
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_BACKEND", "motherduck")
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_NAME", "analytics_db")
        monkeypatch.setattr(
            duckdb_mod.settings, "DUCKDB_MOTHERDUCK_TOKEN", SecretStr("md-secret-token")
        )

        await init_duckdb_client()
        try:
            assert recorded == [
                (("md:analytics_db",), {"config": {"motherduck_token": "md-secret-token"}})
            ]
        finally:
            await close_duckdb_connection()
