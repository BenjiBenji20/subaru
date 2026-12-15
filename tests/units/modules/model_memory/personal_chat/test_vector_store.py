from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from qdrant_client.models import (
    Distance,
    HasIdCondition,
    Modifier,
    PayloadSchemaType,
    RrfQuery,
    SparseVector,
)

from core.settings import settings
from modules.model_memory.personal_chat.schema import (
    MemoryTurnSummary,
    TopicBrief,
    TopicStructuredFacts,
)
from modules.model_memory.personal_chat.vector_store import PersonalMemoryVectorStore


class _FakeEmbedder:
    def __init__(self, dim: int = 4) -> None:
        self.dimensions = dim
        self.detected_dimensions = dim
        self.embed_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        return [[0.25] * self.dimensions for _ in texts]

    async def embed_query(self, query: str) -> list[float]:
        self.query_calls.append(query)
        return [0.5] * self.dimensions


def _make_mock_qdrant_client(*, exists: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        collection_exists=AsyncMock(return_value=exists),
        create_collection=AsyncMock(),
        create_payload_index=AsyncMock(),
        upsert=AsyncMock(),
        query_points=AsyncMock(return_value=SimpleNamespace(points=[])),
        set_payload=AsyncMock(),
    )


def test_user_memory_collection_name_isolation_and_validation() -> None:
    user_a = uuid4()
    user_b = uuid4()

    coll_a = settings.user_memory_collection_name(user_a)
    coll_b = settings.user_memory_collection_name(user_b)
    rag_coll_a = settings.user_collection_name(user_a)

    assert coll_a != coll_b
    assert coll_a != rag_coll_a
    assert coll_a.endswith(f"_memory_{user_a}")
    assert settings.user_memory_collection_name(str(user_a)) == coll_a

    with pytest.raises(ValueError):
        settings.user_memory_collection_name("not-a-uuid")
    with pytest.raises(ValueError):
        settings.user_memory_collection_name("   ")


@pytest.mark.asyncio
async def test_ensure_collection_creates_dense_sparse_and_payload_indexes() -> None:
    user_id = uuid4()
    mock_client = _make_mock_qdrant_client(exists=False)
    embedder = _FakeEmbedder(dim=8)
    store = PersonalMemoryVectorStore(
        embedder=embedder,
        client=mock_client,
        sparse_enabled=True,
        sparse_doc_fn=lambda texts: ([[1, 2] for _ in texts], [[0.6, 0.4] for _ in texts]),
        sparse_query_fn=lambda texts: ([[1] for _ in texts], [[1.0] for _ in texts]),
    )

    coll_name = await store.ensure_collection(user_id)
    assert coll_name == settings.user_memory_collection_name(user_id)

    mock_client.create_collection.assert_awaited_once()
    create_kwargs = mock_client.create_collection.call_args.kwargs
    assert create_kwargs["collection_name"] == coll_name
    assert create_kwargs["vectors_config"]["dense"].size == 8
    assert create_kwargs["vectors_config"]["dense"].distance == Distance.COSINE
    assert create_kwargs["sparse_vectors_config"]["bm25"].modifier == Modifier.IDF

    assert mock_client.create_payload_index.await_count == 4
    indexed = {
        call.kwargs["field_name"]: call.kwargs["field_schema"]
        for call in mock_client.create_payload_index.call_args_list
    }
    assert indexed == {
        "conversation_id": PayloadSchemaType.UUID,
        "record_type": PayloadSchemaType.KEYWORD,
        "topic_ids": PayloadSchemaType.UUID,
        "is_active_branch": PayloadSchemaType.BOOL,
    }

    # Second call hits in-process cache without redundant RPCs
    await store.ensure_collection(user_id)
    assert mock_client.collection_exists.await_count == 1


@pytest.mark.asyncio
async def test_upsert_topic_and_turns_write_named_vectors_and_payloads() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_id = uuid4()
    turn_id_1 = uuid4()
    turn_id_2 = uuid4()

    mock_client = _make_mock_qdrant_client(exists=True)
    embedder = _FakeEmbedder(dim=4)
    store = PersonalMemoryVectorStore(
        embedder=embedder,
        client=mock_client,
        sparse_enabled=True,
        sparse_doc_fn=lambda texts: ([[7, 9] for _ in texts], [[0.8, 0.2] for _ in texts]),
        sparse_query_fn=lambda texts: ([[7] for _ in texts], [[1.0] for _ in texts]),
    )

    topic = TopicBrief(
        id=topic_id,
        conversation_id=conv_id,
        title="Redis Lock TTL",
        summary_brief="Turn #1: Set lock TTL to 90s.",
        structured_facts=TopicStructuredFacts(exact_identifiers=["90s"]),
        turn_count=2,
        last_turn_index=2,
        is_active=True,
        is_current_focus=True,
        version=3,
        last_touched_at=datetime.now(timezone.utc),
    )
    returned_topic_id = await store.upsert_topic(user_id, topic)
    assert returned_topic_id == topic_id

    topic_points = mock_client.upsert.call_args.kwargs["points"]
    assert len(topic_points) == 1
    assert topic_points[0].id == str(topic_id)
    assert "dense" in topic_points[0].vector
    assert isinstance(topic_points[0].vector["bm25"], SparseVector)
    assert topic_points[0].payload["record_type"] == "topic"
    assert topic_points[0].payload["conversation_id"] == str(conv_id)
    assert topic_points[0].payload["is_active_branch"] is True

    turns = [
        MemoryTurnSummary(
            turn_id=str(turn_id_1),
            turn_index=1,
            summary="Agreed on 90s Redis lock TTL.",
            topic_ids=[topic_id],
        ),
        MemoryTurnSummary(
            turn_id=str(turn_id_2),
            turn_index=2,
            summary="Added Lua token-safe lock release.",
            topic_ids=[topic_id],
        ),
    ]
    returned_turn_ids = await store.upsert_turns(user_id, conv_id, turns)
    assert returned_turn_ids == [turn_id_1, turn_id_2]

    turn_points = mock_client.upsert.call_args.kwargs["points"]
    assert len(turn_points) == 2
    assert turn_points[0].payload["record_type"] == "turn"
    assert turn_points[0].payload["topic_ids"] == [str(topic_id)]
    assert turn_points[0].payload["primary_topic_id"] == str(topic_id)
    assert turn_points[1].payload["turn_index"] == 2


@pytest.mark.asyncio
async def test_search_topic_candidates_uses_pure_dense_cosine_not_rrf() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    t1 = uuid4()
    t2 = uuid4()

    mock_client = _make_mock_qdrant_client(exists=True)
    mock_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(id=str(t1), score=1.0002),
            SimpleNamespace(id=str(t2), score=-0.05),
        ]
    )
    embedder = _FakeEmbedder(dim=4)
    sparse_query_mock = lambda texts: (_ for _ in ()).throw(AssertionError("BM25 must not run"))

    store = PersonalMemoryVectorStore(
        embedder=embedder,
        client=mock_client,
        sparse_enabled=True,
        sparse_query_fn=sparse_query_mock,
    )

    candidates = await store.search_topic_candidates(
        user_id,
        conv_id,
        "How should we configure Redis locks?",
        limit=4,
    )

    assert candidates == [(t1, 1.0), (t2, 0.0)]
    call_kwargs = mock_client.query_points.call_args.kwargs
    assert call_kwargs["using"] == "dense"
    assert "prefetch" not in call_kwargs
    must_keys = {cond.key: cond.match.value for cond in call_kwargs["query_filter"].must}
    assert must_keys == {
        "conversation_id": str(conv_id),
        "record_type": "topic",
    }


@pytest.mark.asyncio
async def test_search_memory_for_read_hybrid_rrf_and_must_not_exclusion() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_id = uuid4()
    turn_id = uuid4()
    excluded_id = str(uuid4())

    mock_client = _make_mock_qdrant_client(exists=True)
    topic_point = SimpleNamespace(
        id=str(topic_id),
        score=0.031,
        payload={
            "topic_id": str(topic_id),
            "conversation_id": str(conv_id),
            "title": "PostgreSQL Migration",
            "summary_brief": "Turn #2: Approved Alembic schema.",
            "structured_facts": {"decisions_approvals": ["Approved Alembic schema"]},
            "turn_count": 3,
            "last_turn_index": 5,
            "is_active": True,
            "is_current_focus": False,
            "version": 2,
        },
    )
    turn_point = SimpleNamespace(
        id=str(turn_id),
        score=0.025,
        payload={
            "turn_id": str(turn_id),
            "turn_index": 2,
            "summary": "Approved Alembic migration b856c50a4382.",
            "primary_topic_id": str(topic_id),
        },
    )
    mock_client.query_points.side_effect = [
        SimpleNamespace(points=[topic_point]),
        SimpleNamespace(points=[turn_point]),
    ]

    store = PersonalMemoryVectorStore(
        embedder=_FakeEmbedder(dim=4),
        client=mock_client,
        sparse_enabled=True,
        sparse_doc_fn=lambda texts: ([[1] for _ in texts], [[1.0] for _ in texts]),
        sparse_query_fn=lambda texts: ([[11, 22]], [[0.7, 0.3]]),
    )

    topics, turns = await store.search_memory_for_read(
        user_id,
        conv_id,
        "Alembic migration b856c50a4382",
        exclude_turn_ids=[excluded_id],
        topic_limit=4,
        turn_limit=10,
    )

    assert len(topics) == 1
    assert topics[0].id == topic_id
    assert topics[0].title == "PostgreSQL Migration"
    assert topics[0].score == pytest.approx(0.031)

    assert len(turns) == 1
    assert turns[0].turn_id == str(turn_id)
    assert turns[0].topic_id == topic_id
    assert turns[0].turn_index == 2

    # Verify both concurrent queries used Hybrid RRF (k=60, weights=[1.3, 0.7])
    assert mock_client.query_points.await_count == 2
    topic_call_kwargs = mock_client.query_points.call_args_list[0].kwargs
    turn_call_kwargs = mock_client.query_points.call_args_list[1].kwargs
    assert isinstance(topic_call_kwargs["query"], RrfQuery)
    assert topic_call_kwargs["query"].rrf.k == 60
    assert topic_call_kwargs["query"].rrf.weights == [1.3, 0.7]

    # Verify must_not exclusion applied to turn prefetch filters
    turn_prefetch_filter = turn_call_kwargs["prefetch"][0].filter
    assert turn_prefetch_filter.must_not is not None
    assert isinstance(turn_prefetch_filter.must_not[0], HasIdCondition)
    assert turn_prefetch_filter.must_not[0].has_id == [excluded_id]


@pytest.mark.asyncio
async def test_search_memory_for_read_stopword_only_falls_back_to_dense() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    mock_client = _make_mock_qdrant_client(exists=True)
    mock_client.query_points.side_effect = [
        SimpleNamespace(points=[]),
        SimpleNamespace(points=[]),
    ]

    store = PersonalMemoryVectorStore(
        embedder=_FakeEmbedder(dim=4),
        client=mock_client,
        sparse_enabled=True,
        # Simulate stopword-only BM25 output -> empty sparse indices
        sparse_query_fn=lambda texts: ([[]], [[]]),
    )

    topics, turns = await store.search_memory_for_read(
        user_id,
        conv_id,
        "what about that",
    )

    assert topics == []
    assert turns == []
    assert mock_client.query_points.await_count == 2
    for call in mock_client.query_points.call_args_list:
        assert call.kwargs["using"] == "dense"
        assert "prefetch" not in call.kwargs


@pytest.mark.asyncio
async def test_set_turns_branch_active_updates_scoped_payload() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    t1 = uuid4()
    t2 = uuid4()

    mock_client = _make_mock_qdrant_client(exists=True)
    store = PersonalMemoryVectorStore(
        embedder=_FakeEmbedder(dim=4),
        client=mock_client,
        sparse_enabled=False,
    )

    count = await store.set_turns_branch_active(
        user_id,
        conv_id,
        [t1, str(t2), t1],  # duplicate t1 should be deduplicated
        is_active=False,
    )

    assert count == 2
    mock_client.set_payload.assert_awaited_once()
    kwargs = mock_client.set_payload.call_args.kwargs
    assert kwargs["collection_name"] == settings.user_memory_collection_name(user_id)
    assert kwargs["payload"] == {"is_active_branch": False}
    must_conds = kwargs["points"].must
    assert any(
        isinstance(c, HasIdCondition) and set(c.has_id) == {str(t1), str(t2)}
        for c in must_conds
    )
