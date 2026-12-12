from uuid import uuid4

import pytest

from modules.mcp_server.context import get_request_scope, tool_request_scope
from modules.mcp_server.schema import ToolRequestScope
from modules.rag.chunkings.schema import AssetMetadata
from modules.rag.retriever.schema import RetrievedChunk


def _make_chunk(asset_key: str | None = None, chunk_type: str = "text") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        score=0.85,
        chunk_type=chunk_type,
        content="sample chunk content",
        asset_metadata=(
            AssetMetadata(asset_id=f"asset_{chunk_type}_1", asset_key=asset_key)
            if asset_key
            else None
        ),
    )


def test_request_scope_defaults_to_none() -> None:
    assert get_request_scope() is None


def test_tool_request_scope_sets_and_resets_context() -> None:
    doc_id = uuid4()
    user_id = uuid4()
    scope = ToolRequestScope(
        user_id=user_id, thread_id="thread-1", document_ids=[doc_id]
    )

    with tool_request_scope(scope) as active:
        assert active is scope
        assert get_request_scope() is scope
        assert get_request_scope().thread_id == "thread-1"
        assert get_request_scope().document_ids == [doc_id]
        assert get_request_scope().user_id == user_id

    assert get_request_scope() is None


def test_tool_request_scope_resets_even_on_exception() -> None:
    user_id = uuid4()
    scope = ToolRequestScope(user_id=user_id, thread_id="thread-err")

    with pytest.raises(RuntimeError, match="boom"):
        with tool_request_scope(scope):
            assert get_request_scope() is scope
            raise RuntimeError("boom")

    assert get_request_scope() is None


@pytest.mark.anyio
async def test_tool_request_scope_supports_async_context_manager() -> None:
    user_id = uuid4()
    scope = ToolRequestScope(user_id=user_id, thread_id="thread-async")

    async with tool_request_scope(scope) as active:
        assert active is scope
        assert get_request_scope() is scope

    assert get_request_scope() is None

    with pytest.raises(RuntimeError, match="async boom"):
        async with tool_request_scope(scope):
            assert get_request_scope() is scope
            raise RuntimeError("async boom")

    assert get_request_scope() is None


def test_register_chunks_tracks_ids_and_only_s3_asset_keys() -> None:
    user_id = uuid4()
    scope = ToolRequestScope(user_id=user_id)
    img_chunk = _make_chunk(asset_key="s3://bucket/docs/fig1.png", chunk_type="image")
    table_chunk = _make_chunk(asset_key="duckdb://tabular_store.duckdb#sales_q1", chunk_type="table")
    text_chunk = _make_chunk(asset_key=None, chunk_type="text")

    scope.register_chunks([img_chunk, table_chunk, text_chunk])

    assert scope.seen_chunk_ids == {img_chunk.chunk_id, table_chunk.chunk_id, text_chunk.chunk_id}
    assert scope.allowed_asset_keys == {"s3://bucket/docs/fig1.png"}
