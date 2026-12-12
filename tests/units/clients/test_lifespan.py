import pytest

import main as main_module


@pytest.mark.anyio
class TestAppLifespan:
    async def test_happy_lifespan_initializes_and_closes_all_clients_in_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                events.append("sync_rbac_enums")
                return {}

        monkeypatch.setattr(
            main_module, "init_postgres_client", record("init_postgres")
        )
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", record("init_s3"))
        monkeypatch.setattr(
            main_module, "calibrate_reranker", record("calibrate_reranker")
        )
        monkeypatch.setattr(
            main_module, "init_redis_client", record("init_redis")
        )
        monkeypatch.setattr(
            main_module, "init_duckdb_client", record("init_duckdb")
        )
        monkeypatch.setattr(
            main_module, "init_model_clients", record("init_models")
        )
        monkeypatch.setattr(
            main_module, "init_embedder_client", record("init_embedder")
        )
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(
            main_module, "close_qdrant_connection", record("close_qdrant")
        )
        monkeypatch.setattr(
            main_module, "close_postgres_connection", record("close_postgres")
        )
        monkeypatch.setattr(
            main_module, "close_embedder_connection", record("close_embedder")
        )
        monkeypatch.setattr(
            main_module, "close_model_connection", record("close_openai")
        )
        monkeypatch.setattr(
            main_module, "close_redis_connection", record("close_redis")
        )
        class FakeMCPLifespan:
            def __call__(self, app):
                return self

            async def __aenter__(self) -> None:
                events.append("mcp_lifespan_enter")

            async def __aexit__(self, exc_type, exc, tb) -> None:
                events.append("mcp_lifespan_exit")

        monkeypatch.setattr(
            main_module, "close_duckdb_connection", record("close_duckdb")
        )
        monkeypatch.setattr(
            main_module, "mcp_http_app", type("FakeMCPApp", (), {"lifespan": FakeMCPLifespan()})()
        )

        monkeypatch.setattr(main_module.settings, "RERANKER_CALIBRATE_ON_STARTUP", False)
        async with main_module.lifespan(main_module.app):
            assert events == [
                "init_postgres",
                "sync_rbac_enums",
                "init_qdrant",
                "init_s3",
                "init_redis",
                "init_duckdb",
                "init_models",
                "init_embedder",
                "mcp_lifespan_enter",
            ]

        assert events == [
            "init_postgres",
            "sync_rbac_enums",
            "init_qdrant",
            "init_s3",
            "init_redis",
            "init_duckdb",
            "init_models",
            "init_embedder",
            "mcp_lifespan_enter",
            "mcp_lifespan_exit",
            "close_s3",
            "close_qdrant",
            "close_postgres",
            "close_embedder",
            "close_openai",
            "close_redis",
            "close_duckdb",
        ]

    async def test_happy_lifespan_runs_reranker_calibration_when_opted_in(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                return {}

        class FakeMCPLifespan:
            def __call__(self, app):
                return self

            async def __aenter__(self) -> None:
                return None

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        monkeypatch.setattr(main_module.settings, "RERANKER_ENABLED", True)
        monkeypatch.setattr(main_module.settings, "RERANKER_BACKEND", "litellm_rerank")
        monkeypatch.setattr(main_module.settings, "RERANKER_CALIBRATE_ON_STARTUP", True)
        monkeypatch.setattr(main_module, "init_postgres_client", record("init_postgres"))
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", record("init_s3"))
        monkeypatch.setattr(
            main_module, "calibrate_reranker", record("calibrate_reranker")
        )
        monkeypatch.setattr(main_module, "init_redis_client", record("init_redis"))
        monkeypatch.setattr(main_module, "init_duckdb_client", record("init_duckdb"))
        monkeypatch.setattr(main_module, "init_model_clients", record("init_models"))
        monkeypatch.setattr(main_module, "init_embedder_client", record("init_embedder"))
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(
            main_module, "close_qdrant_connection", record("close_qdrant")
        )
        monkeypatch.setattr(
            main_module, "close_postgres_connection", record("close_postgres")
        )
        monkeypatch.setattr(
            main_module, "close_embedder_connection", record("close_embedder")
        )
        monkeypatch.setattr(
            main_module, "close_model_connection", record("close_openai")
        )
        monkeypatch.setattr(main_module, "close_redis_connection", record("close_redis"))
        monkeypatch.setattr(
            main_module, "close_duckdb_connection", record("close_duckdb")
        )
        monkeypatch.setattr(
            main_module,
            "mcp_http_app",
            type("FakeMCPApp", (), {"lifespan": FakeMCPLifespan()})(),
        )

        async with main_module.lifespan(main_module.app):
            assert "calibrate_reranker" in events

    async def test_sad_partial_startup_failure_closes_clients_and_reraises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                events.append("sync_rbac_enums")
                return {}

        async def fail_s3() -> None:
            events.append("init_s3_fail")
            raise RuntimeError("MinIO offline")

        monkeypatch.setattr(
            main_module, "init_postgres_client", record("init_postgres")
        )
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", fail_s3)
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(
            main_module, "close_qdrant_connection", record("close_qdrant")
        )
        monkeypatch.setattr(
            main_module, "close_postgres_connection", record("close_postgres")
        )
        monkeypatch.setattr(
            main_module, "close_embedder_connection", record("close_embedder")
        )
        monkeypatch.setattr(
            main_module, "close_model_connection", record("close_openai")
        )
        monkeypatch.setattr(
            main_module, "close_redis_connection", record("close_redis")
        )
        monkeypatch.setattr(
            main_module, "close_duckdb_connection", record("close_duckdb")
        )

        with pytest.raises(RuntimeError, match="MinIO offline"):
            async with main_module.lifespan(main_module.app):
                pytest.fail("Lifespan should not yield after startup failure")

        assert events == [
            "init_postgres",
            "sync_rbac_enums",
            "init_qdrant",
            "init_s3_fail",
            "close_s3",
            "close_qdrant",
            "close_postgres",
            "close_embedder",
            "close_openai",
            "close_redis",
            "close_duckdb",
        ]

    async def test_edge_shutdown_continues_closing_remaining_clients_on_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                events.append("sync_rbac_enums")
                return {}

        async def fail_qdrant_close() -> None:
            events.append("close_qdrant_fail")
            raise RuntimeError("Qdrant close failed")

        monkeypatch.setattr(
            main_module, "init_postgres_client", record("init_postgres")
        )
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", record("init_s3"))
        monkeypatch.setattr(
            main_module, "calibrate_reranker", record("calibrate_reranker")
        )
        monkeypatch.setattr(
            main_module, "init_redis_client", record("init_redis")
        )
        monkeypatch.setattr(
            main_module, "init_duckdb_client", record("init_duckdb")
        )
        monkeypatch.setattr(
            main_module, "init_model_clients", record("init_models")
        )
        monkeypatch.setattr(
            main_module, "init_embedder_client", record("init_embedder")
        )
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(
            main_module, "close_qdrant_connection", fail_qdrant_close
        )
        monkeypatch.setattr(
            main_module, "close_postgres_connection", record("close_postgres")
        )
        monkeypatch.setattr(
            main_module, "close_embedder_connection", record("close_embedder")
        )
        monkeypatch.setattr(
            main_module, "close_model_connection", record("close_openai")
        )
        monkeypatch.setattr(
            main_module, "close_redis_connection", record("close_redis")
        )
        class FakeMCPLifespan:
            def __call__(self, app):
                return self

            async def __aenter__(self) -> None:
                events.append("mcp_lifespan_enter")

            async def __aexit__(self, exc_type, exc, tb) -> None:
                events.append("mcp_lifespan_exit")

        monkeypatch.setattr(
            main_module, "close_duckdb_connection", record("close_duckdb")
        )
        monkeypatch.setattr(
            main_module, "mcp_http_app", type("FakeMCPApp", (), {"lifespan": FakeMCPLifespan()})()
        )

        monkeypatch.setattr(main_module.settings, "RERANKER_CALIBRATE_ON_STARTUP", False)
        async with main_module.lifespan(main_module.app):
            pass

        assert events == [
            "init_postgres",
            "sync_rbac_enums",
            "init_qdrant",
            "init_s3",
            "init_redis",
            "init_duckdb",
            "init_models",
            "init_embedder",
            "mcp_lifespan_enter",
            "mcp_lifespan_exit",
            "close_s3",
            "close_qdrant_fail",
            "close_postgres",
            "close_embedder",
            "close_openai",
            "close_redis",
            "close_duckdb",
        ]


def test_app_wires_lifespan_context() -> None:
    assert main_module.app.router.lifespan_context is not None


def test_app_mounts_mcp_server_route() -> None:
    assert any(getattr(route, "path", None) == "/mcp" for route in main_module.app.routes)
