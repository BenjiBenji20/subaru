from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr

import clients.qdrant_client as qdrant_module
from core.settings import settings


class FakeAsyncQdrantClient:
    """Offline stand-in for AsyncQdrantClient that records constructor args with zero network calls."""

    def __init__(
        self,
        *,
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
        prefer_grpc: bool = False,
    ):
        self.url = url
        self.api_key = api_key
        self.path = path
        self.prefer_grpc = prefer_grpc
        self.close = AsyncMock(return_value=None)


# =======================================================
# Fixture-Backed Qdrant Client Tests
# =======================================================


@pytest.mark.anyio
class TestMockedQdrantClient:
    async def test_happy_fixture_replaces_qdrant_singleton(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        assert qdrant_module.qdrant_client() is mock_qdrant_client

    async def test_happy_default_collection_and_vector_operations(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        client = qdrant_module.qdrant_client()

        collections_res = await client.get_collections()
        exists = await client.collection_exists("documents")
        upsert_res = await client.upsert(collection_name="documents", points=[])
        query_res = await client.query_points(
            collection_name="documents", query=[0.1, 0.2, 0.3, 0.4]
        )
        delete_res = await client.delete(
            collection_name="documents", points_selector={"points": ["id-1"]}
        )

        assert collections_res.collections == []
        assert exists is True
        assert upsert_res.status == "completed"
        assert query_res.points == []
        assert delete_res.status == "completed"

        mock_qdrant_client.get_collections.assert_awaited_once()
        mock_qdrant_client.collection_exists.assert_awaited_once_with("documents")
        mock_qdrant_client.upsert.assert_awaited_once_with(
            collection_name="documents", points=[]
        )
        mock_qdrant_client.query_points.assert_awaited_once_with(
            collection_name="documents", query=[0.1, 0.2, 0.3, 0.4]
        )
        mock_qdrant_client.delete.assert_awaited_once_with(
            collection_name="documents", points_selector={"points": ["id-1"]}
        )

    async def test_happy_close_qdrant_connection_awaits_client_close(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        await qdrant_module.close_qdrant_connection()
        mock_qdrant_client.close.assert_awaited_once()

    async def test_sad_query_points_propagates_error(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.query_points.side_effect = RuntimeError(
            "Qdrant cluster unreachable"
        )

        with pytest.raises(RuntimeError, match="Qdrant cluster unreachable"):
            await qdrant_module.qdrant_client().query_points(
                collection_name="documents", query=[0.1, 0.2]
            )

    async def test_sad_close_propagates_error(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.close.side_effect = RuntimeError("Connection close failed")

        with pytest.raises(RuntimeError, match="Connection close failed"):
            await qdrant_module.close_qdrant_connection()


# =======================================================
# Qdrant Client Lifecycle & Settings Tests (No Network)
# =======================================================


@pytest.mark.anyio
class TestQdrantClientLifecycleAndConfig:
    async def test_edge_qdrant_client_returns_none_before_init(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(qdrant_module, "_qdrant_client", None)
        assert qdrant_module.qdrant_client() is None

    async def test_edge_close_is_noop_when_uninitialized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(qdrant_module, "_qdrant_client", None)
        await qdrant_module.close_qdrant_connection()
        assert qdrant_module.qdrant_client() is None

    async def test_happy_init_uses_configured_endpoint_and_secret_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(qdrant_module, "_qdrant_client", None)
        monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", FakeAsyncQdrantClient)
        monkeypatch.setattr(
            settings, "QDRANT_CLUSTER_ENDPOINT", "https://cluster.qdrant.test:6333"
        )
        monkeypatch.setattr(
            settings, "QDRANT_API_KEY", SecretStr("qdrant-secret-key")
        )

        await qdrant_module.init_qdrant_client()
        client = qdrant_module.qdrant_client()

        assert isinstance(client, FakeAsyncQdrantClient)
        assert client.url == "https://cluster.qdrant.test:6333"
        assert client.api_key == "qdrant-secret-key"

        await qdrant_module.close_qdrant_connection()
        client.close.assert_awaited_once()

    async def test_edge_init_passes_none_api_key_when_unset_or_blank(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(qdrant_module, "_qdrant_client", None)
        monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", FakeAsyncQdrantClient)
        monkeypatch.setattr(
            settings, "QDRANT_CLUSTER_ENDPOINT", "http://localhost:6333"
        )
        monkeypatch.setattr(settings, "QDRANT_API_KEY", None)

        await qdrant_module.init_qdrant_client()
        client = qdrant_module.qdrant_client()

        assert isinstance(client, FakeAsyncQdrantClient)
        assert client.url == "http://localhost:6333"
        assert client.api_key is None

        # Blank SecretStr("") must also normalize to None (no bogus api-key header)
        monkeypatch.setattr(settings, "QDRANT_API_KEY", SecretStr("   "))
        await qdrant_module.init_qdrant_client()
        assert qdrant_module.qdrant_client().api_key is None

    async def test_edge_init_with_none_endpoint_passes_none_without_network(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(qdrant_module, "_qdrant_client", None)
        monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", FakeAsyncQdrantClient)
        monkeypatch.setattr(settings, "QDRANT_CLUSTER_ENDPOINT", None)
        monkeypatch.setattr(settings, "QDRANT_API_KEY", None)

        await qdrant_module.init_qdrant_client()
        client = qdrant_module.qdrant_client()

        assert isinstance(client, FakeAsyncQdrantClient)
        assert client.url is None
        assert client.api_key is None

    async def test_edge_reinit_replaces_existing_singleton(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(qdrant_module, "_qdrant_client", None)
        monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", FakeAsyncQdrantClient)
        monkeypatch.setattr(settings, "QDRANT_API_KEY", SecretStr("first-key"))
        monkeypatch.setattr(
            settings, "QDRANT_CLUSTER_ENDPOINT", "https://first.qdrant.test:6333"
        )

        await qdrant_module.init_qdrant_client()
        first_client = qdrant_module.qdrant_client()

        monkeypatch.setattr(settings, "QDRANT_API_KEY", SecretStr("second-key"))
        monkeypatch.setattr(
            settings, "QDRANT_CLUSTER_ENDPOINT", "https://second.qdrant.test:6333"
        )
        await qdrant_module.init_qdrant_client()
        second_client = qdrant_module.qdrant_client()

        assert second_client is not first_client
        first_client.close.assert_awaited_once()
        assert isinstance(second_client, FakeAsyncQdrantClient)
        assert second_client.url == "https://second.qdrant.test:6333"
        assert second_client.api_key == "second-key"

    async def test_happy_embedded_local_path_and_prefer_grpc_modes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(qdrant_module, "_qdrant_client", None)
        monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", FakeAsyncQdrantClient)
        local_dir = tmp_path / "embedded_qdrant"
        monkeypatch.setattr(settings, "QDRANT_CLUSTER_ENDPOINT", None)
        monkeypatch.setattr(settings, "QDRANT_LOCAL_PATH", str(local_dir))
        monkeypatch.setattr(settings, "QDRANT_PREFER_GRPC", False)

        await qdrant_module.init_qdrant_client()
        embedded = qdrant_module.qdrant_client()
        assert isinstance(embedded, FakeAsyncQdrantClient)
        assert embedded.path == str(local_dir)
        assert embedded.url is None
        assert local_dir.exists()

        # In-memory embedded path works without creating a directory
        monkeypatch.setattr(settings, "QDRANT_LOCAL_PATH", ":memory:")
        await qdrant_module.init_qdrant_client()
        mem_client = qdrant_module.qdrant_client()
        assert mem_client.path == ":memory:"

        # Remote endpoint with prefer_grpc=True
        monkeypatch.setattr(settings, "QDRANT_CLUSTER_ENDPOINT", "http://qdrant:6333")
        monkeypatch.setattr(settings, "QDRANT_PREFER_GRPC", True)
        await qdrant_module.init_qdrant_client()
        grpc_client = qdrant_module.qdrant_client()
        assert grpc_client.url == "http://qdrant:6333"
        assert grpc_client.prefer_grpc is True
        await qdrant_module.close_qdrant_connection()
