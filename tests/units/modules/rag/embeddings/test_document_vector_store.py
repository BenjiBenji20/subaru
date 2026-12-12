from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import numpy as np
import pytest
from types import SimpleNamespace
from llama_index.core.schema import MetadataMode, NodeRelationship, TextNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client.http.models import PayloadSchemaType
from tenacity import wait_none

from modules.rag.chunkings.schema import AssetMetadata, DocumentChunk, DocumentMetadata
from core.settings import settings
import modules.rag.embeddings.document_vector_store as dvs_module
from modules.rag.embeddings.document_vector_store import DocumentVectorStore
from modules.rag.embeddings.schema import EmbeddedChunk

_REAL_GET_SPARSE_MODEL = dvs_module._get_sparse_model


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def make_embedded_chunk(
    *,
    content: str | None = "Body content",
    embed_text: str | None = "Header\nBody content",
    chunk_type: str = "text",
    with_links: bool = False,
    with_asset: bool = False,
    vectors: list[float] | None = None,
) -> EmbeddedChunk:
    parent_id = uuid4() if with_links else None
    prev_id = uuid4() if with_links else None
    next_id = uuid4() if with_links else None
    asset = (
        AssetMetadata(
            bbox=[10, 20, 300, 400],
            asset_id="report_abcdef123456_001",
            asset_key="duckdb://tabular_store.duckdb#report",
        )
        if with_asset
        else None
    )
    chunk = DocumentChunk(
        id=uuid4(),
        document_id=uuid4(),
        type=chunk_type,
        embed_text=embed_text,
        content=content,
        metadata=DocumentMetadata(
            source="docs/report.pdf",
            page=2,
            path="Results > Table 1",
            parent_id=parent_id,
            prev_id=prev_id,
            next_id=next_id,
            content_hash="abcdef123456",
            user_id=uuid4(),
        ),
        asset_metadata=asset,
    )
    return EmbeddedChunk(chunk=chunk, vectors=vectors or [0.1, 0.2, 0.3])


@pytest.fixture(autouse=True)
def stub_fastembed_sparse_model(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stub FastEmbed SparseTextEmbedding so unit tests stay offline and fast."""
    fake_model = MagicMock()
    fake_model.embed.side_effect = lambda texts: [
        SimpleNamespace(indices=np.array([1, 2]), values=np.array([1.5, 0.8]))
        for _ in texts
    ]
    fake_model.query_embed.side_effect = lambda texts: [
        SimpleNamespace(indices=np.array([1, 2]), values=np.array([1.0, 1.0]))
        for _ in texts
    ]
    monkeypatch.setattr(dvs_module, "_get_sparse_model", lambda _name: fake_model)
    return fake_model


@pytest.fixture
def vector_store_wrapper(
    mock_qdrant_client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> DocumentVectorStore:
    """Isolated DocumentVectorStore backed by mock_qdrant_client with instant retries."""
    monkeypatch.setattr(DocumentVectorStore.upsert.retry, "wait", wait_none())
    monkeypatch.setattr(QdrantVectorStore, "async_add", AsyncMock(return_value=[]))
    return DocumentVectorStore(
        vector_name="dense",
        collection_name=settings.user_collection_name(uuid4()),
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_init_defaults_and_custom_configuration(
    mock_qdrant_client: MagicMock, stub_fastembed_sparse_model: MagicMock
) -> None:
    user_col = settings.user_collection_name(uuid4())
    default_store = DocumentVectorStore(vector_name="dense", collection_name=user_col)
    assert default_store.collection_name == user_col
    assert default_store.vector_store.collection_name == user_col
    assert default_store.vector_store.dense_vector_name == "dense"
    assert default_store.vector_store.sparse_vector_name == "bm25"
    assert default_store.vector_store.enable_hybrid is True
    assert default_store.vector_store.fastembed_sparse_model == "Qdrant/bm25"
    assert default_store.vector_store.text_key == "content"
    assert default_store.vector_store._aclient is mock_qdrant_client
    assert default_store.payload_indexes == [
        {"field_name": "document_id", "field_schema": PayloadSchemaType.UUID},
        {"field_name": "chunk_type", "field_schema": PayloadSchemaType.KEYWORD},
        {"field_name": "content_hash", "field_schema": PayloadSchemaType.KEYWORD},
    ]
    assert default_store.vector_store._payload_indexes == default_store.payload_indexes

    with pytest.raises(ValueError, match="collection_name"):
        DocumentVectorStore(vector_name="dense", collection_name="   ")

    # Verify doc encoder uses embed() and query encoder uses query_embed() (plus empty-list safety)
    assert default_store.vector_store._sparse_doc_fn is not None
    assert default_store.vector_store._sparse_query_fn is not None
    assert default_store.vector_store._sparse_doc_fn([]) == ([], [])
    assert default_store.vector_store._sparse_query_fn([]) == ([], [])
    doc_idx, doc_val = default_store.vector_store._sparse_doc_fn(["hello world"])
    qry_idx, qry_val = default_store.vector_store._sparse_query_fn(["hello world"])
    assert doc_idx == [[1, 2]] and doc_val == [[1.5, 0.8]]
    assert qry_idx == [[1, 2]] and qry_val == [[1.0, 1.0]]
    stub_fastembed_sparse_model.embed.assert_called_once_with(["hello world"])
    stub_fastembed_sparse_model.query_embed.assert_called_once_with(["hello world"])

    custom_store = DocumentVectorStore(
        vector_name="text_dense",
        collection_name="custom_collection",
        text_key="body",
        sparse_vector_name="lexical",
    )
    assert custom_store.collection_name == "custom_collection"
    assert custom_store.vector_store.collection_name == "custom_collection"
    assert custom_store.vector_store.dense_vector_name == "text_dense"
    assert custom_store.vector_store.sparse_vector_name == "lexical"
    assert custom_store.vector_store.text_key == "body"


def test_sparse_disabled_skips_fastembed_and_disables_hybrid(
    mock_qdrant_client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    def _fail_if_called(_name: str):
        nonlocal called
        called = True
        raise AssertionError("FastEmbed must not be initialized when SPARSE_ENABLED=False")

    monkeypatch.setattr(dvs_module, "_get_sparse_model", _fail_if_called)
    monkeypatch.setattr(settings, "SPARSE_ENABLED", False)

    store = DocumentVectorStore(vector_name="dense", collection_name="dense_only_col")
    assert called is False
    assert store.enable_hybrid is False
    assert store.vector_store.enable_hybrid is False


def test_get_sparse_model_forwards_fastembed_cache_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dvs_module.clear_sparse_model_cache()
    recorded: list[dict] = []
    sentinel_model = MagicMock()

    def _fake_sparse(**kwargs):
        recorded.append(kwargs)
        return sentinel_model

    monkeypatch.setattr(dvs_module, "SparseTextEmbedding", _fake_sparse)
    monkeypatch.setattr(settings, "FASTEMBED_CACHE_PATH", "/app/.cache/fastembed")
    try:
        m1 = _REAL_GET_SPARSE_MODEL("custom/bm25")
        m2 = _REAL_GET_SPARSE_MODEL("custom/bm25")
        assert m1 is sentinel_model
        assert m2 is sentinel_model
        assert recorded == [
            {"model_name": "custom/bm25", "cache_dir": "/app/.cache/fastembed"}
        ]
    finally:
        dvs_module.clear_sparse_model_cache()


# ---------------------------------------------------------------------------
# _to_node Mapping & Edge Cases
# ---------------------------------------------------------------------------


def test_to_node_minimal_text_chunk(vector_store_wrapper: DocumentVectorStore) -> None:
    emb = make_embedded_chunk(with_links=False, with_asset=False, vectors=[0.5, 0.25])

    node = vector_store_wrapper._to_node(emb)

    assert isinstance(node, TextNode)
    assert node.id_ == str(emb.chunk.id)
    assert node.embedding == [0.5, 0.25]
    assert node.text == "Body content"
    assert node.metadata["source"] == "docs/report.pdf"
    assert node.metadata["page"] == 2
    assert node.metadata["path"] == "Results > Table 1"
    assert node.metadata["content_hash"] == "abcdef123456"
    assert node.metadata["user_id"] == str(emb.chunk.metadata.user_id)
    assert node.metadata["chunk_type"] == "text"
    assert node.metadata["document_id"] == str(emb.chunk.document_id)
    assert node.metadata["embed_text"] == "Header\nBody content"
    assert "asset_metadata" not in node.metadata
    assert node.ref_doc_id == str(emb.chunk.document_id)
    assert set(node.relationships.keys()) == {NodeRelationship.SOURCE}
    assert node.relationships[NodeRelationship.SOURCE].node_id == str(
        emb.chunk.document_id
    )
    # BM25 embed content keeps section `path` + text, and excludes noisy IDs/URLs/hashes
    bm25_text = node.get_content(metadata_mode=MetadataMode.EMBED)
    assert "Results > Table 1" in bm25_text
    assert "Body content" in bm25_text
    assert "abcdef123456" not in bm25_text
    assert "docs/report.pdf" not in bm25_text
    assert str(emb.chunk.document_id) not in bm25_text
    assert str(emb.chunk.metadata.user_id) not in bm25_text
    llm_text = node.get_content(metadata_mode=MetadataMode.LLM)
    assert str(emb.chunk.metadata.user_id) not in llm_text


def test_to_node_omits_user_id_when_none(vector_store_wrapper: DocumentVectorStore) -> None:
    emb = make_embedded_chunk(with_links=False, with_asset=False, vectors=[0.5, 0.25])
    emb.chunk.metadata.user_id = None

    node = vector_store_wrapper._to_node(emb)

    assert "user_id" not in node.metadata


def test_to_node_maps_asset_metadata_and_relationships(
    vector_store_wrapper: DocumentVectorStore,
) -> None:
    emb = make_embedded_chunk(
        chunk_type="table",
        with_links=True,
        with_asset=True,
        vectors=[0.9, 0.1],
    )

    node = vector_store_wrapper._to_node(emb)

    assert node.metadata["chunk_type"] == "table"
    assert node.metadata["asset_metadata"] == {
        "bbox": [10, 20, 300, 400],
        "asset_id": "report_abcdef123456_001",
        "asset_key": "duckdb://tabular_store.duckdb#report",
    }
    assert node.metadata["parent_id"] == str(emb.chunk.metadata.parent_id)
    assert node.metadata["prev_id"] == str(emb.chunk.metadata.prev_id)
    assert node.metadata["next_id"] == str(emb.chunk.metadata.next_id)

    assert node.relationships[NodeRelationship.PARENT].node_id == str(
        emb.chunk.metadata.parent_id
    )
    assert node.relationships[NodeRelationship.PREVIOUS].node_id == str(
        emb.chunk.metadata.prev_id
    )
    assert node.relationships[NodeRelationship.NEXT].node_id == str(
        emb.chunk.metadata.next_id
    )


@pytest.mark.parametrize(
    ("content", "embed_text", "expected_text"),
    [
        ("raw content", "embed text", "raw content"),
        (None, "embed fallback", "embed fallback"),
        ("", "embed fallback", "embed fallback"),
        (None, None, ""),
    ],
)
def test_to_node_text_fallback_order(
    vector_store_wrapper: DocumentVectorStore,
    content: str | None,
    embed_text: str | None,
    expected_text: str,
) -> None:
    emb = make_embedded_chunk(content=content, embed_text=embed_text)
    node = vector_store_wrapper._to_node(emb)
    assert node.text == expected_text


# ---------------------------------------------------------------------------
# upsert: Happy Paths, Edge Cases, Retries, and Sad Paths
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestDocumentVectorStoreUpsert:
    async def test_happy_upsert_converts_and_adds_all_nodes(
        self, vector_store_wrapper: DocumentVectorStore
    ) -> None:
        emb_1 = make_embedded_chunk(content="First", vectors=[1.0, 0.0])
        emb_2 = make_embedded_chunk(
            content="Second", chunk_type="image", with_asset=True, vectors=[0.0, 1.0]
        )

        await vector_store_wrapper.upsert([emb_1, emb_2])

        add_mock: AsyncMock = vector_store_wrapper.vector_store.async_add
        add_mock.assert_awaited_once()
        passed_nodes: list[TextNode] = add_mock.call_args.args[0]
        assert len(passed_nodes) == 2
        assert [n.id_ for n in passed_nodes] == [str(emb_1.chunk.id), str(emb_2.chunk.id)]
        assert [n.embedding for n in passed_nodes] == [[1.0, 0.0], [0.0, 1.0]]

    async def test_edge_upsert_none_returns_early_without_calling_qdrant(
        self, vector_store_wrapper: DocumentVectorStore
    ) -> None:
        await vector_store_wrapper.upsert(None)  # type: ignore[arg-type]
        vector_store_wrapper.vector_store.async_add.assert_not_awaited()

    async def test_edge_upsert_empty_list_calls_async_add_with_empty_nodes(
        self, vector_store_wrapper: DocumentVectorStore
    ) -> None:
        await vector_store_wrapper.upsert([])
        vector_store_wrapper.vector_store.async_add.assert_awaited_once_with([])

    @pytest.mark.parametrize(
        "transient_exc",
        [
            httpx.ReadTimeout("Timed out reading Qdrant response"),
            httpx.ConnectError("Network error reaching Qdrant"),
            ConnectionError("Connection reset by peer"),
        ],
    )
    async def test_happy_upsert_retries_transient_errors_and_recovers(
        self, vector_store_wrapper: DocumentVectorStore, transient_exc: Exception
    ) -> None:
        vector_store_wrapper.vector_store.async_add.side_effect = [
            transient_exc,
            transient_exc,
            [],
        ]
        emb = make_embedded_chunk()

        await vector_store_wrapper.upsert([emb])

        assert vector_store_wrapper.vector_store.async_add.await_count == 3

    @pytest.mark.parametrize(
        "transient_exc",
        [
            httpx.ReadTimeout("Timed out"),
            httpx.ConnectError("Network down"),
            ConnectionError("Reset"),
        ],
    )
    async def test_sad_upsert_exhausts_4_retries_and_reraises(
        self, vector_store_wrapper: DocumentVectorStore, transient_exc: Exception
    ) -> None:
        vector_store_wrapper.vector_store.async_add.side_effect = transient_exc
        emb = make_embedded_chunk()

        with pytest.raises(type(transient_exc)):
            await vector_store_wrapper.upsert([emb])

        assert vector_store_wrapper.vector_store.async_add.await_count == 4

    async def test_sad_upsert_does_not_retry_non_retryable_errors(
        self, vector_store_wrapper: DocumentVectorStore
    ) -> None:
        vector_store_wrapper.vector_store.async_add.side_effect = ValueError(
            "Invalid vector dimensions"
        )
        emb = make_embedded_chunk()

        with pytest.raises(ValueError, match="Invalid vector dimensions"):
            await vector_store_wrapper.upsert([emb])

        assert vector_store_wrapper.vector_store.async_add.await_count == 1

    async def test_happy_ensure_payload_indexes_creates_all_indexes_when_collection_exists(
        self, vector_store_wrapper: DocumentVectorStore, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.collection_exists.return_value = True

        await vector_store_wrapper.ensure_payload_indexes()

        mock_qdrant_client.collection_exists.assert_awaited_once_with(
            vector_store_wrapper.collection_name
        )
        assert mock_qdrant_client.create_payload_index.await_count == 3
        called_fields = [
            (call.kwargs["field_name"], call.kwargs["field_schema"])
            for call in mock_qdrant_client.create_payload_index.call_args_list
        ]
        assert called_fields == [
            ("document_id", PayloadSchemaType.UUID),
            ("chunk_type", PayloadSchemaType.KEYWORD),
            ("content_hash", PayloadSchemaType.KEYWORD),
        ]

    async def test_edge_ensure_payload_indexes_skips_when_collection_missing(
        self, vector_store_wrapper: DocumentVectorStore, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.collection_exists.return_value = False

        await vector_store_wrapper.ensure_payload_indexes()

        mock_qdrant_client.create_payload_index.assert_not_awaited()
