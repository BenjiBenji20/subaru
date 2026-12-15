from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import modules.model_memory.personal_chat.pruner as pruner_mod
import modules.rag.retriever.document_reranker as reranker_mod
from modules.model_memory.personal_chat.pruner import MemoryPrunerEngine
from modules.model_memory.personal_chat.schema import (
    MemoryPruneBudget,
    MemoryTurnPointer,
    TopicBrief,
)
from modules.rag.retriever.calibration import RerankerAnchors


def _make_topic(title: str, brief: str, score: float = 0.02) -> TopicBrief:
    return TopicBrief(
        id=uuid4(),
        conversation_id=uuid4(),
        title=title,
        summary_brief=brief,
        score=score,
    )


def _make_turn(turn_id: str, summary: str, turn_index: int, score: float = 0.02) -> MemoryTurnPointer:
    return MemoryTurnPointer(
        turn_id=turn_id,
        summary=summary,
        turn_index=turn_index,
        score=score,
    )


def _patch_reranker(
    monkeypatch: pytest.MonkeyPatch,
    scores_by_call: list[list[float]],
) -> AsyncMock:
    """Mock Two-Anchor calibration (0..1 identity) and reranker_client responses."""
    monkeypatch.setattr(pruner_mod, "is_reranker_active", lambda: True)
    monkeypatch.setattr(reranker_mod, "is_reranker_active", lambda: True)
    monkeypatch.setattr(
        reranker_mod,
        "calibrate_reranker",
        AsyncMock(return_value=RerankerAnchors(neg_anchor=0.0, pos_anchor=1.0)),
    )

    responses = [
        SimpleNamespace(
            results=[
                {"index": idx, "relevance_score": score}
                for idx, score in enumerate(scores)
            ]
        )
        for scores in scores_by_call
    ]
    client_mock = AsyncMock(side_effect=responses)
    monkeypatch.setattr(reranker_mod, "reranker_client", client_mock)
    return client_mock


@pytest.mark.asyncio
async def test_prune_brand_new_unrelated_subject_returns_empty_topics_and_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_reranker(monkeypatch, [[0.18, 0.12], [0.20, 0.10]])
    engine = MemoryPrunerEngine()

    topics = [
        _make_topic("Memory Management", "Turn #1: Redis 24h TTL."),
        _make_topic("SQL Migration", "Turn #2: Added memory schema."),
    ]
    turns = [
        _make_turn(str(uuid4()), "Discussed Redis TTL.", 1),
        _make_turn("turn_2", "Ran alembic upgrade head.", 2),
    ]

    kept_topics, kept_turns, fallback = await engine.prune(
        query="How do I fix CSS 100dvh viewport height on Safari?",
        candidate_topics=topics,
        candidate_turns=turns,
    )

    assert kept_topics == []
    assert kept_turns == []
    assert fallback is False


@pytest.mark.asyncio
async def test_prune_dominant_hit_cuts_weak_tail_via_relative_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Topics: #0 = 0.90 (kept), #1 = 0.50 (< 0.90 * 0.65 = 0.585 -> dropped!)
    # Turns: #0 = 0.92 (kept), #1 = 0.70 (>= 0.92 * 0.55 = 0.506 -> kept), #2 = 0.42 (dropped!)
    _patch_reranker(monkeypatch, [[0.90, 0.50], [0.92, 0.70, 0.42]])
    engine = MemoryPrunerEngine()

    t_mem = _make_topic("Memory Management", "Turn #4: Redis lock uses NX EX 30.")
    t_css = _make_topic("Window Viewport", "Turn #5: Use 100dvh.")
    turns = [
        _make_turn(str(uuid4()), "Turn #4 lock details.", 4),
        _make_turn(str(uuid4()), "Turn #3 Redis 24h TTL.", 3),
        _make_turn("turn_1", "Turn #1 initial greeting.", 1),
    ]

    kept_topics, kept_turns, fallback = await engine.prune(
        query="What lock TTL did we choose for Redis?",
        candidate_topics=[t_mem, t_css],
        candidate_turns=turns,
    )

    assert fallback is False
    assert [t.id for t in kept_topics] == [t_mem.id]
    assert kept_topics[0].score == pytest.approx(0.90)
    assert [p.turn_index for p in kept_turns] == [4, 3]
    assert kept_turns[0].score == pytest.approx(0.92)


@pytest.mark.asyncio
async def test_prune_respects_token_budget_and_max_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_reranker(monkeypatch, [[0.95, 0.90, 0.88]])
    engine = MemoryPrunerEngine()

    turns = [
        _make_turn(str(uuid4()), " ".join(["summary"] * 40), 1),
        _make_turn(str(uuid4()), " ".join(["details"] * 40), 2),
        _make_turn(str(uuid4()), " ".join(["more"] * 40), 3),
    ]

    _, kept_turns, fallback = await engine.prune(
        query="Give me everything",
        candidate_topics=[],
        candidate_turns=turns,
        turn_budget=MemoryPruneBudget(
            max_k=5,
            min_score=0.35,
            relative_ratio=0.55,
            token_budget=50,
        ),
    )

    assert fallback is False
    assert len(kept_turns) == 1
    assert kept_turns[0].turn_index == 1


@pytest.mark.asyncio
async def test_prune_when_reranker_disabled_preserves_small_rrf_scores_with_fallback_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pruner_mod, "is_reranker_active", lambda: False)
    engine = MemoryPrunerEngine()

    # Typical tiny RRF scores (~0.015 - 0.032) must NOT be wiped out by min_score=0.45
    topics = [
        _make_topic("Memory Management", "Turn #1: Postgres + Redis.", score=0.031),
        _make_topic("Window Viewport", "Turn #5: 100dvh fix.", score=0.022),
        _make_topic("Extra Topic", "Turn #9: Should be cut by max_k=2.", score=0.018),
    ]
    turns = [
        _make_turn(str(uuid4()), "Turn #4 lock.", 4, score=0.029),
        _make_turn("turn_2", "Turn #2 schema.", 2, score=0.019),
    ]

    kept_topics, kept_turns, fallback = await engine.prune(
        query="Back to memory",
        candidate_topics=topics,
        candidate_turns=turns,
    )

    assert fallback is True
    assert len(kept_topics) == 2
    assert [t.title for t in kept_topics] == ["Memory Management", "Window Viewport"]
    assert len(kept_turns) == 2


@pytest.mark.asyncio
async def test_prune_recovers_on_reranker_exception_and_handles_empty_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pruner_mod, "is_reranker_active", lambda: True)
    monkeypatch.setattr(
        reranker_mod,
        "calibrate_reranker",
        AsyncMock(side_effect=RuntimeError("reranker unavailable")),
    )
    engine = MemoryPrunerEngine()

    assert await engine.prune("   ", [_make_topic("A", "B")], []) == ([], [], False)
    assert await engine.prune("valid query", [], []) == ([], [], False)

    topic = _make_topic("Memory Management", "Turn #1: Resilient fallback.", score=0.025)
    kept_topics, kept_turns, fallback = await engine.prune(
        query="Memory fallback test",
        candidate_topics=[topic],
        candidate_turns=[],
    )

    assert fallback is True
    assert len(kept_topics) == 1
    assert kept_topics[0].id == topic.id
    assert kept_turns == []
