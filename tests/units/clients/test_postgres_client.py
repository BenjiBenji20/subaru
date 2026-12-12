from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import text

import clients.postgres_client as postgres_module
from core.settings import settings


class FakeBeginContext:
    """Offline async context manager stand-in for AsyncEngine.begin()."""

    def __init__(self, conn: MagicMock, *, begin_error: Exception | None = None):
        self.conn = conn
        self.begin_error = begin_error

    async def __aenter__(self) -> MagicMock:
        if self.begin_error is not None:
            raise self.begin_error
        return self.conn

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None


class FakeAsyncEngine:
    """Offline stand-in for SQLAlchemy AsyncEngine with zero network calls."""

    def __init__(
        self,
        url: str,
        *,
        begin_error: Exception | None = None,
        execute_error: Exception | None = None,
        **kwargs,
    ):
        self.url = url
        self.kwargs = kwargs
        self.conn = MagicMock()
        self.conn.execute = (
            AsyncMock(side_effect=execute_error)
            if execute_error is not None
            else AsyncMock(return_value=MagicMock())
        )
        self.begin_ctx = FakeBeginContext(self.conn, begin_error=begin_error)
        self.dispose = AsyncMock(return_value=None)

    def begin(self) -> FakeBeginContext:
        return self.begin_ctx


# =======================================================
# Fixture-Backed Postgres Client Tests (Offline)
# =======================================================


@pytest.mark.anyio
class TestMockedPostgresClient:
    async def test_happy_fixture_replaces_engine_and_session_factory(
        self, mock_postgres_client: SimpleNamespace
    ) -> None:
        assert postgres_module.get_db_engine() is mock_postgres_client.engine
        assert (
            postgres_module.postgres_session() is mock_postgres_client.session_factory
        )

    async def test_happy_default_connection_and_session_operations(
        self, mock_postgres_client: SimpleNamespace
    ) -> None:
        engine = postgres_module.get_db_engine()
        session_factory = postgres_module.postgres_session()

        async with engine.begin() as conn:
            res = await conn.execute(text("SELECT 1"))
            assert res.scalar() == 1

        async with session_factory() as session:
            session_res = await session.execute(text("SELECT 1"))
            await session.commit()
            assert session_res.scalar_one() == 1

        mock_postgres_client.conn.execute.assert_awaited_once()
        mock_postgres_client.session.execute.assert_awaited_once()
        mock_postgres_client.session.commit.assert_awaited_once()

    async def test_happy_close_postgres_connection_disposes_engine_and_clears_singletons(
        self, mock_postgres_client: SimpleNamespace
    ) -> None:
        await postgres_module.close_postgres_connection()

        mock_postgres_client.engine.dispose.assert_awaited_once()
        assert postgres_module.get_db_engine() is None
        assert postgres_module.postgres_session() is None

    async def test_sad_session_execute_propagates_error(
        self, mock_postgres_client: SimpleNamespace
    ) -> None:
        mock_postgres_client.session.execute.side_effect = RuntimeError(
            "Unique constraint violation"
        )

        with pytest.raises(RuntimeError, match="Unique constraint violation"):
            async with postgres_module.postgres_session()() as session:
                await session.execute(text("INSERT INTO docs VALUES (1)"))

    async def test_sad_close_postgres_connection_propagates_error_and_clears_singletons(
        self, mock_postgres_client: SimpleNamespace
    ) -> None:
        mock_postgres_client.engine.dispose.side_effect = RuntimeError("Dispose failed")

        with pytest.raises(RuntimeError, match="Dispose failed"):
            await postgres_module.close_postgres_connection()

        assert postgres_module.get_db_engine() is None
        assert postgres_module.postgres_session() is None


# =======================================================
# Postgres Client Lifecycle & Settings Tests (No Network)
# =======================================================


@pytest.mark.anyio
class TestPostgresClientLifecycleAndConfig:
    async def test_edge_getters_return_none_before_init(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(postgres_module, "_engine", None)
        monkeypatch.setattr(postgres_module, "session_factory", None)

        assert postgres_module.get_db_engine() is None
        assert postgres_module.postgres_session() is None

    async def test_edge_close_postgres_connection_is_noop_when_uninitialized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(postgres_module, "_engine", None)
        monkeypatch.setattr(postgres_module, "session_factory", None)

        await postgres_module.close_postgres_connection()

        assert postgres_module.get_db_engine() is None
        assert postgres_module.postgres_session() is None

    async def test_happy_init_postgres_client_builds_engine_sessionmaker_and_runs_select_1(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created_engines: list[FakeAsyncEngine] = []
        sessionmaker_calls: list[tuple[tuple, dict]] = []

        def fake_create_engine(url: str, **kwargs) -> FakeAsyncEngine:
            engine = FakeAsyncEngine(url, **kwargs)
            created_engines.append(engine)
            return engine

        fakesession_factory = MagicMock()

        def fake_sessionmaker(*args, **kwargs):
            sessionmaker_calls.append((args, kwargs))
            return fakesession_factory

        monkeypatch.setattr(postgres_module, "_engine", None)
        monkeypatch.setattr(postgres_module, "session_factory", None)
        monkeypatch.setattr(postgres_module, "create_async_engine", fake_create_engine)
        monkeypatch.setattr(postgres_module, "async_sessionmaker", fake_sessionmaker)
        monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
        monkeypatch.setattr(
            settings, "DATABASE_URL", "postgresql://user:pass@db.test:5432/rag"
        )

        await postgres_module.init_postgres_client()

        assert len(created_engines) == 1
        engine = created_engines[0]
        assert postgres_module.get_db_engine() is engine
        assert postgres_module.postgres_session() is fakesession_factory
        assert engine.url == "postgresql+asyncpg://user:pass@db.test:5432/rag"
        assert engine.kwargs == {
            "echo": False,
            "pool_size": 5,
            "max_overflow": 10,
            "pool_pre_ping": True,
            "pool_recycle": 3600,
        }
        assert sessionmaker_calls == [((engine,), {"expire_on_commit": False})]

        engine.conn.execute.assert_awaited_once()
        executed_stmt = engine.conn.execute.await_args.args[0]
        assert str(executed_stmt) == "SELECT 1"

        await postgres_module.close_postgres_connection()
        engine.dispose.assert_awaited_once()

    async def test_edge_reinit_postgres_client_disposes_previous_engine_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created_engines: list[FakeAsyncEngine] = []

        def fake_create_engine(url: str, **kwargs) -> FakeAsyncEngine:
            engine = FakeAsyncEngine(url, **kwargs)
            created_engines.append(engine)
            return engine

        monkeypatch.setattr(postgres_module, "_engine", None)
        monkeypatch.setattr(postgres_module, "session_factory", None)
        monkeypatch.setattr(postgres_module, "create_async_engine", fake_create_engine)
        monkeypatch.setattr(
            postgres_module, "async_sessionmaker", lambda *a, **kw: MagicMock()
        )
        monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
        monkeypatch.setattr(
            settings, "DATABASE_URL", "postgresql://user:pass@first.test:5432/rag"
        )

        await postgres_module.init_postgres_client()
        first_engine = created_engines[0]

        monkeypatch.setattr(
            settings, "DATABASE_URL", "postgresql://user:pass@second.test:5432/rag"
        )
        await postgres_module.init_postgres_client()
        second_engine = created_engines[1]

        first_engine.dispose.assert_awaited_once()
        assert postgres_module.get_db_engine() is second_engine
        assert second_engine.url == "postgresql+asyncpg://user:pass@second.test:5432/rag"

        await postgres_module.close_postgres_connection()
        second_engine.dispose.assert_awaited_once()

    async def test_sad_init_postgres_client_connection_failure_disposes_engine_clears_singletons_and_reraises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created_engines: list[FakeAsyncEngine] = []

        def fake_create_engine(url: str, **kwargs) -> FakeAsyncEngine:
            engine = FakeAsyncEngine(
                url, execute_error=ConnectionError("Postgres unreachable"), **kwargs
            )
            created_engines.append(engine)
            return engine

        monkeypatch.setattr(postgres_module, "_engine", None)
        monkeypatch.setattr(postgres_module, "session_factory", None)
        monkeypatch.setattr(postgres_module, "create_async_engine", fake_create_engine)
        monkeypatch.setattr(
            postgres_module, "async_sessionmaker", lambda *a, **kw: MagicMock()
        )
        monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
        monkeypatch.setattr(
            settings, "DATABASE_URL", "postgresql://user:pass@down.test:5432/rag"
        )

        with pytest.raises(ConnectionError, match="Postgres unreachable"):
            await postgres_module.init_postgres_client()

        assert len(created_engines) == 1
        created_engines[0].dispose.assert_awaited_once()
        assert postgres_module.get_db_engine() is None
        assert postgres_module.postgres_session() is None

    async def test_sad_init_postgres_client_raises_value_error_when_database_url_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(postgres_module, "_engine", None)
        monkeypatch.setattr(postgres_module, "session_factory", None)
        monkeypatch.setattr(settings, "DATABASE_URL", None)
        monkeypatch.setattr(settings, "TEST_DATABASE_URL", None)

        with pytest.raises(ValueError, match="DATABASE_URL is not configured"):
            await postgres_module.init_postgres_client()

        assert postgres_module.get_db_engine() is None
        assert postgres_module.postgres_session() is None

    async def test_happy_init_forwards_ssl_and_pgbouncer_connect_args(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created_engines: list[FakeAsyncEngine] = []

        def fake_create_engine(url: str, **kwargs) -> FakeAsyncEngine:
            engine = FakeAsyncEngine(url, **kwargs)
            created_engines.append(engine)
            return engine

        monkeypatch.setattr(postgres_module, "_engine", None)
        monkeypatch.setattr(postgres_module, "session_factory", None)
        monkeypatch.setattr(postgres_module, "create_async_engine", fake_create_engine)
        monkeypatch.setattr(
            postgres_module, "async_sessionmaker", lambda *a, **kw: MagicMock()
        )
        monkeypatch.setattr(settings, "ENVIRONMENT", "prod")
        monkeypatch.setattr(settings, "DB_DISABLE_PREPARED_STATEMENTS", False)
        monkeypatch.setattr(
            settings,
            "DATABASE_URL",
            "postgresql://u:p@aws-0.pooler.supabase.com:6543/postgres?schema=public&sslmode=require&pgbouncer=true",
        )

        await postgres_module.init_postgres_client()

        assert len(created_engines) == 1
        engine = created_engines[0]
        assert engine.url == "postgresql+asyncpg://u:p@aws-0.pooler.supabase.com:6543/postgres"
        assert engine.kwargs["connect_args"] == {
            "ssl": "require",
            "statement_cache_size": 0,
        }
        await postgres_module.close_postgres_connection()


# =======================================================
# Settings async_database_url Normalization Tests
# =======================================================


@pytest.mark.parametrize(
    ("env", "db_url", "test_db_url", "expected"),
    [
        (
            "dev",
            "postgresql://u:p@host:5432/db",
            None,
            "postgresql+asyncpg://u:p@host:5432/db",
        ),
        (
            "prod",
            "postgres://u:p@host:5432/db?schema=public",
            None,
            "postgresql+asyncpg://u:p@host:5432/db",
        ),
        (
            "dev",
            "postgresql+asyncpg://u:p@host:5432/db",
            None,
            "postgresql+asyncpg://u:p@host:5432/db",
        ),
        (
            "test",
            "postgresql://u:p@prod-host:5432/prod",
            "postgresql://u:p@test-host:5432/test_db?schema=public",
            "postgresql+asyncpg://u:p@test-host:5432/test_db",
        ),
        (
            "test",
            "postgresql://u:p@fallback:5432/db",
            None,
            "postgresql+asyncpg://u:p@fallback:5432/db",
        ),
    ],
)
def test_async_database_url_normalization(
    monkeypatch: pytest.MonkeyPatch,
    env: str,
    db_url: str | None,
    test_db_url: str | None,
    expected: str,
) -> None:
    monkeypatch.setattr(settings, "ENVIRONMENT", env)
    monkeypatch.setattr(settings, "DATABASE_URL", db_url)
    monkeypatch.setattr(settings, "TEST_DATABASE_URL", test_db_url)

    assert settings.async_database_url == expected
