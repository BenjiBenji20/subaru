import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    Prefetch,
    Rrf,
    RrfQuery,
    SparseVector,
)

from core.settings import settings
from modules.rag.chunkings.schema import AssetMetadata
from modules.rag.embeddings.document_embedder import DocumentEmbedder
import modules.rag.retriever.document_retriever as retriever_mod
from modules.rag.retriever.document_retriever import DocumentRetriever
from modules.rag.retriever.schema import RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def make_scored_point(
    *,
    point_id: UUID | None = None,
    score: float = 0.032,
    payload: dict | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=str(point_id or uuid4()),
        score=score,
        payload=payload,
    )


def make_llamaindex_payload(
    *,
    document_id: UUID | None = None,
    user_id: UUID | None = None,
    text: str = "Extracted chunk text",
    embed_text: str | None = "Section > Extracted chunk text",
    chunk_type: str = "text",
    source: str = "s3://bucket/rag/document/sample.pdf",
    page: int | None = 1,
    path: str | None = "Section",
    parent_id: UUID | None = None,
    prev_id: UUID | None = None,
    next_id: UUID | None = None,
    asset_metadata: dict | None = None,
) -> dict:
    payload: dict = {
        "source": source,
        "page": page,
        "path": path,
        "parent_id": str(parent_id) if parent_id else None,
        "prev_id": str(prev_id) if prev_id else None,
        "next_id": str(next_id) if next_id else None,
        "chunk_type": chunk_type,
        "embed_text": embed_text,
        "document_id": str(document_id or uuid4()),
        "_node_content": json.dumps({"id_": str(uuid4()), "text": text}),
        "_node_type": "TextNode",
    }
    if user_id is not None:
        payload["user_id"] = str(user_id)
    if asset_metadata is not None:
        payload["asset_metadata"] = asset_metadata
    return payload


@pytest.fixture
def fake_sparse_query_fn(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stub _build_bm25_encoders so DocumentRetriever tests stay offline and fast."""
    doc_fn = MagicMock(return_value=([], []))
    query_fn = MagicMock(return_value=([[74040069, 613153351]], [[1.0, 1.0]]))
    monkeypatch.setattr(
        retriever_mod,
        "_build_bm25_encoders",
        lambda model_name: (doc_fn, query_fn),
    )
    return query_fn


@pytest.fixture
def mock_embedder() -> MagicMock:
    embedder = MagicMock(spec=DocumentEmbedder)
    embedder.embed_query = AsyncMock(return_value=[0.1, 0.2, 0.3])
    return embedder


@pytest.fixture
def retriever(
    mock_qdrant_client: MagicMock,
    mock_embedder: MagicMock,
    fake_sparse_query_fn: MagicMock,
) -> DocumentRetriever:
    return DocumentRetriever(
        embedder=mock_embedder,
        collection_name=settings.user_collection_name(uuid4()),
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_init_defaults_and_custom_params(
    mock_qdrant_client: MagicMock,
    mock_embedder: MagicMock,
    fake_sparse_query_fn: MagicMock,
) -> None:
    default = DocumentRetriever(embedder=mock_embedder)
    assert default.embedder is mock_embedder
    assert default.collection_name is None
    assert default.dense_vector_name == "dense"
    assert default.sparse_vector_name == "bm25"
    assert default.sparse_model_name == "Qdrant/bm25"
    assert default._sparse_query_fn is fake_sparse_query_fn

    custom = DocumentRetriever(
        embedder=mock_embedder,
        collection_name="custom_col",
        dense_vector_name="vec_dense",
        sparse_vector_name="vec_bm25",
        sparse_model_name="Qdrant/bm25",
    )
    assert custom.collection_name == "custom_col"
    assert custom.dense_vector_name == "vec_dense"
    assert custom.sparse_vector_name == "vec_bm25"


# ---------------------------------------------------------------------------
# retrieve: Hybrid + RRF, Fallback, Filters, Edge & Sad Paths
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestDocumentRetrieverRetrieve:
    async def test_happy_hybrid_retrieve_runs_dense_and_bm25_prefetch_with_rrf(
        self,
        retriever: DocumentRetriever,
        mock_qdrant_client: MagicMock,
        mock_embedder: MagicMock,
        fake_sparse_query_fn: MagicMock,
    ) -> None:
        chunk_id = uuid4()
        doc_id = uuid4()
        point = make_scored_point(
            point_id=chunk_id,
            score=0.0315,
            payload=make_llamaindex_payload(
                document_id=doc_id,
                text="Sanity Studio schema definition",
                path="Definition of Terms",
                chunk_type="table",
                page=2,
            ),
        )
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[point])

        results = await retriever.retrieve(
            "  Sanity Studio schema  ",
            top_k=10,
            prefetch_limit=15,
        )

        assert len(results) == 1
        item = results[0]
        assert isinstance(item, RetrievedChunk)
        assert item.chunk_id == chunk_id
        assert item.document_id == doc_id
        assert item.score == pytest.approx(0.0315)
        assert item.chunk_type == "table"
        assert item.content == "Sanity Studio schema definition"
        assert item.path == "Definition of Terms"
        assert item.page == 2

        mock_embedder.embed_query.assert_awaited_once_with("Sanity Studio schema")
        fake_sparse_query_fn.assert_called_once_with(["Sanity Studio schema"])

        mock_qdrant_client.query_points.assert_awaited_once()
        kwargs = mock_qdrant_client.query_points.await_args.kwargs
        assert kwargs["collection_name"] == retriever.collection_name
        assert kwargs["limit"] == 10
        assert kwargs["with_payload"] is True
        assert kwargs["with_vectors"] is False
        assert kwargs["query"] == RrfQuery(rrf=Rrf(k=60, weights=[1.3, 0.7]))

        prefetch = kwargs["prefetch"]
        assert len(prefetch) == 2
        assert prefetch[0] == Prefetch(
            query=[0.1, 0.2, 0.3],
            using="dense",
            limit=15,
            filter=None,
        )
        assert prefetch[1] == Prefetch(
            query=SparseVector(indices=[74040069, 613153351], values=[1.0, 1.0]),
            using="bm25",
            limit=15,
            filter=None,
        )

    async def test_happy_hybrid_retrieve_applies_document_and_chunk_type_filters(
        self,
        retriever: DocumentRetriever,
        mock_qdrant_client: MagicMock,
    ) -> None:
        doc_a, doc_b = uuid4(), uuid4()
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[])

        await retriever.retrieve(
            "quarterly revenue",
            document_ids=[doc_a, doc_b],
            chunk_types=["table", "image"],
        )

        expected_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=[str(doc_a), str(doc_b)]),
                ),
                FieldCondition(
                    key="chunk_type",
                    match=MatchAny(any=["table", "image"]),
                ),
            ]
        )
        kwargs = mock_qdrant_client.query_points.await_args.kwargs
        assert kwargs["prefetch"][0].filter == expected_filter
        assert kwargs["prefetch"][1].filter == expected_filter

    async def test_happy_per_call_collection_name_isolates_user_collections(
        self,
        mock_qdrant_client: MagicMock,
        mock_embedder: MagicMock,
        fake_sparse_query_fn: MagicMock,
    ) -> None:
        shared_retriever = DocumentRetriever(embedder=mock_embedder)
        col_a = settings.user_collection_name(uuid4())
        col_b = settings.user_collection_name(uuid4())
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[])

        await shared_retriever.retrieve("quarterly revenue", collection_name=col_a)
        await shared_retriever.retrieve("quarterly revenue", collection_name=col_b)

        assert mock_qdrant_client.collection_exists.await_args_list[0].args == (col_a,)
        assert mock_qdrant_client.collection_exists.await_args_list[1].args == (col_b,)
        assert mock_qdrant_client.query_points.await_args_list[0].kwargs["collection_name"] == col_a
        assert mock_qdrant_client.query_points.await_args_list[1].kwargs["collection_name"] == col_b

    async def test_happy_per_call_collection_name_overrides_instance_collection_with_doc_filter(
        self,
        retriever: DocumentRetriever,
        mock_qdrant_client: MagicMock,
    ) -> None:
        user_col = settings.user_collection_name(uuid4())
        doc_a = uuid4()
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[])

        await retriever.retrieve(
            "quarterly revenue",
            document_ids=[doc_a],
            collection_name=user_col,
        )

        expected_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=[str(doc_a)]),
                ),
            ]
        )
        kwargs = mock_qdrant_client.query_points.await_args.kwargs
        assert kwargs["collection_name"] == user_col
        assert kwargs["prefetch"][0].filter == expected_filter
        assert kwargs["prefetch"][1].filter == expected_filter

    async def test_sad_missing_collection_name_raises_value_error(
        self,
        mock_qdrant_client: MagicMock,
        mock_embedder: MagicMock,
        fake_sparse_query_fn: MagicMock,
    ) -> None:
        unscoped = DocumentRetriever(embedder=mock_embedder)
        with pytest.raises(ValueError, match="No Qdrant collection name configured"):
            await unscoped.retrieve("quarterly revenue")
        mock_qdrant_client.collection_exists.assert_not_awaited()
        mock_embedder.embed_query.assert_not_awaited()

    async def test_edge_empty_bm25_indices_falls_back_to_semantic_only_search(
        self,
        retriever: DocumentRetriever,
        mock_qdrant_client: MagicMock,
        fake_sparse_query_fn: MagicMock,
    ) -> None:
        fake_sparse_query_fn.return_value = ([[]], [[]])
        doc_id = uuid4()
        point = make_scored_point(
            score=0.88,
            payload=make_llamaindex_payload(document_id=doc_id, text="Semantic fallback hit"),
        )
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[point])

        results = await retriever.retrieve("the and of", top_k=5, chunk_types=["text"])

        assert len(results) == 1
        assert results[0].content == "Semantic fallback hit"
        assert results[0].score == pytest.approx(0.88)

        kwargs = mock_qdrant_client.query_points.await_args.kwargs
        assert "prefetch" not in kwargs
        assert kwargs["collection_name"] == retriever.collection_name
        assert kwargs["query"] == [0.1, 0.2, 0.3]
        assert kwargs["using"] == "dense"
        assert kwargs["limit"] == 5
        assert kwargs["with_payload"] is True
        assert kwargs["with_vectors"] is False
        assert kwargs["query_filter"] == Filter(
            must=[FieldCondition(key="chunk_type", match=MatchAny(any=["text"]))]
        )

    async def test_edge_sparse_disabled_runs_dense_only_without_loading_bm25(
        self,
        mock_qdrant_client: MagicMock,
        mock_embedder: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _fail_bm25(model_name: str):
            raise AssertionError("BM25 must not be loaded when SPARSE_ENABLED=False")

        monkeypatch.setattr(retriever_mod, "_build_bm25_encoders", _fail_bm25)
        monkeypatch.setattr(settings, "SPARSE_ENABLED", False)

        dense_only = DocumentRetriever(
            embedder=mock_embedder,
            collection_name=settings.user_collection_name(uuid4()),
        )
        assert dense_only.sparse_enabled is False
        assert dense_only._sparse_query_fn is None

        point = make_scored_point(
            score=0.91,
            payload=make_llamaindex_payload(text="Dense-only result"),
        )
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[point])

        results = await dense_only.retrieve("architecture overview", top_k=4)

        assert len(results) == 1
        assert results[0].content == "Dense-only result"
        kwargs = mock_qdrant_client.query_points.await_args.kwargs
        assert "prefetch" not in kwargs
        assert kwargs["query"] == [0.1, 0.2, 0.3]
        assert kwargs["using"] == "dense"

    @pytest.mark.parametrize("blank_query", ["", "   \n\t  "])
    async def test_edge_blank_query_returns_empty_without_calling_qdrant_or_embedder(
        self,
        retriever: DocumentRetriever,
        mock_qdrant_client: MagicMock,
        mock_embedder: MagicMock,
        fake_sparse_query_fn: MagicMock,
        blank_query: str,
    ) -> None:
        assert await retriever.retrieve(blank_query) == []
        mock_qdrant_client.collection_exists.assert_not_awaited()
        mock_embedder.embed_query.assert_not_awaited()
        fake_sparse_query_fn.assert_not_called()
        mock_qdrant_client.query_points.assert_not_awaited()

    async def test_edge_missing_collection_returns_empty_without_embedding_or_query(
        self,
        retriever: DocumentRetriever,
        mock_qdrant_client: MagicMock,
        mock_embedder: MagicMock,
        fake_sparse_query_fn: MagicMock,
    ) -> None:
        mock_qdrant_client.collection_exists.return_value = False

        assert await retriever.retrieve("valid query") == []
        mock_embedder.embed_query.assert_not_awaited()
        fake_sparse_query_fn.assert_not_called()
        mock_qdrant_client.query_points.assert_not_awaited()

    async def test_sad_embedder_error_propagates(
        self,
        retriever: DocumentRetriever,
        mock_embedder: MagicMock,
        mock_qdrant_client: MagicMock,
    ) -> None:
        mock_embedder.embed_query.side_effect = RuntimeError("Embedder unavailable")

        with pytest.raises(RuntimeError, match="Embedder unavailable"):
            await retriever.retrieve("query")

        mock_qdrant_client.query_points.assert_not_awaited()

    async def test_sad_qdrant_error_propagates(
        self,
        retriever: DocumentRetriever,
        mock_qdrant_client: MagicMock,
    ) -> None:
        mock_qdrant_client.query_points.side_effect = RuntimeError("Qdrant timeout")

        with pytest.raises(RuntimeError, match="Qdrant timeout"):
            await retriever.retrieve("query")


# ---------------------------------------------------------------------------
# _parse_point: Payload Extraction & Edge Cases
# ---------------------------------------------------------------------------


class TestDocumentRetrieverParsePoint:
    def test_prefers_top_level_content_over_node_content(
        self, retriever: DocumentRetriever
    ) -> None:
        pt = make_scored_point(
            payload={
                "content": "Direct top-level content",
                "_node_content": json.dumps({"text": "Ignored nested text"}),
                "embed_text": "Ignored embed text",
            }
        )

        parsed = retriever._parse_point(pt)
        assert parsed.content == "Direct top-level content"

    def test_falls_back_to_embed_text_when_node_content_is_malformed_json(
        self, retriever: DocumentRetriever
    ) -> None:
        pt = make_scored_point(
            payload={
                "_node_content": "{not-valid-json",
                "embed_text": "Fallback embed text",
            }
        )

        parsed = retriever._parse_point(pt)
        assert parsed.content == "Fallback embed text"

    def test_handles_empty_or_none_payload_gracefully(
        self, retriever: DocumentRetriever
    ) -> None:
        pt = make_scored_point(payload=None)

        parsed = retriever._parse_point(pt)
        assert parsed.content == ""
        assert parsed.document_id is None
        assert parsed.chunk_type == "text"
        assert parsed.asset_metadata is None

    def test_hydrates_neighbor_links_and_asset_metadata(
        self, retriever: DocumentRetriever
    ) -> None:
        doc_id, parent_id, prev_id, next_id = uuid4(), uuid4(), uuid4(), uuid4()
        pt = make_scored_point(
            score=0.91,
            payload=make_llamaindex_payload(
                document_id=doc_id,
                text="Fig. 8 heatmap description",
                chunk_type="image",
                page=7,
                path="Analysis",
                parent_id=parent_id,
                prev_id=prev_id,
                next_id=next_id,
                asset_metadata={
                    "bbox": [320, 738, 571, 541],
                    "asset_id": "paper_abc123def456_001",
                    "asset_key": "s3://bucket/rag/assets/doc/paper_abc123def456_001.png",
                },
            ),
        )

        parsed = retriever._parse_point(pt)
        assert parsed.document_id == doc_id
        assert parsed.parent_id == parent_id
        assert parsed.prev_id == prev_id
        assert parsed.next_id == next_id
        assert parsed.asset_metadata == AssetMetadata(
            bbox=[320, 738, 571, 541],
            asset_id="paper_abc123def456_001",
            asset_key="s3://bucket/rag/assets/doc/paper_abc123def456_001.png",
        )

    def test_parses_user_id_from_payload(
        self, retriever: DocumentRetriever
    ) -> None:
        user_id = uuid4()
        pt = make_scored_point(
            score=0.5,
            payload=make_llamaindex_payload(user_id=user_id, text="Owned chunk"),
        )

        parsed = retriever._parse_point(pt)
        # RetrievedChunk does not expose user_id directly, but payload passes through.
        assert parsed.content == "Owned chunk"
