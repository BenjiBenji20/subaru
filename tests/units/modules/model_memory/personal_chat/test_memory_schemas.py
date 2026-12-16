from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from modules.mcp_server.resources.turn_memory.schema import TurnDetail
from modules.model_memory.personal_chat.schema import (
    DEFAULT_TOPIC_PRUNE_BUDGET,
    DEFAULT_TURN_PRUNE_BUDGET,
    ConversationMemoryPort,
    DriftHint,
    DriftHintDecision,
    MemoryReadContext,
    MemoryReadRequest,
    MemoryTurnPointer,
    MemoryTurnSummary,
    MemoryWriteRequest,
    SummarizerInput,
    SummarizerOutput,
    TopicAction,
    TopicBrief,
    TopicCandidate,
    TopicStructuredFacts,
    TurnSummaryItem,
    TurnToSummarize,
)
from modules.router.personal_chat.schema import TurnPointer
from shares.route_enums import PipelineRoute


def test_summarizer_output_requires_target_topic_for_upsert() -> None:
    with pytest.raises(ValidationError, match="target_topic_id is required"):
        SummarizerOutput(
            turn_summaries=[TurnSummaryItem(turn_index=1, summary="Decided Redis 24h TTL.")],
            topic_action=TopicAction.UPSERT_ACTIVE,
            target_topic_id=None,
            topic_title="Memory Design",
            updated_summary_brief="Turn #1: Redis uses 24h TTL.",
        )


def test_summarizer_output_normalizes_create_new_and_self_bridge() -> None:
    tid = uuid4()
    created = SummarizerOutput(
        turn_summaries=[
            TurnSummaryItem(turn_index=6, summary="Confirmed Safari bug."),
            TurnSummaryItem(turn_index=5, summary="Started mobile viewport discussion."),
        ],
        topic_action=TopicAction.CREATE_NEW,
        target_topic_id=tid,
        topic_title="  Window Viewport  ",
        updated_summary_brief="  Turn #5: Investigating 100dvh fix.  ",
    )
    assert created.target_topic_id is None
    assert created.topic_title == "Window Viewport"
    assert created.updated_summary_brief == "Turn #5: Investigating 100dvh fix."
    assert [i.turn_index for i in created.turn_summaries] == [5, 6]

    self_bridge = SummarizerOutput(
        turn_summaries=[TurnSummaryItem(turn_index=8, summary="Updated lock policy.")],
        topic_action=TopicAction.UPSERT_EXISTING,
        target_topic_id=tid,
        topic_title="Memory Design",
        updated_summary_brief="Turn #8: Lock TTL is 30s.",
        secondary_topic_id=tid,
        secondary_bridge_note="Should be stripped since secondary == target.",
    )
    assert self_bridge.secondary_topic_id is None
    assert self_bridge.secondary_bridge_note is None


def test_memory_turn_summary_is_compatible_with_mcp_turn_detail() -> None:
    turn = MemoryTurnSummary(
        turn_id=str(uuid4()),
        turn_index=4,
        summary="Decided Redis 24h TTL and Postgres fallback.",
        user_query="Should we use Redis or Postgres?",
        assistant_answer="Postgres is source of truth; Redis is 24h cache.",
    )
    detail = TurnDetail.model_validate(turn.model_dump(mode="json"))
    assert detail.turn_id == turn.turn_id
    assert detail.turn_index == 4
    assert detail.user_query == turn.user_query
    assert detail.assistant_answer == turn.assistant_answer
    assert detail.summary == turn.summary


def test_memory_turn_pointer_is_compatible_with_router_turn_pointer() -> None:
    pointer = MemoryTurnPointer(
        turn_id=str(uuid4()),
        summary="Defined Topic Buckets v2.",
        turn_index=2,
        topic_id=uuid4(),
        score=0.88,
    )
    router_pointer = TurnPointer.model_validate(pointer.model_dump())
    assert router_pointer.turn_id == pointer.turn_id
    assert router_pointer.summary == pointer.summary
    assert router_pointer.turn_index == 2
    assert router_pointer.score == pytest.approx(0.88)


def test_topic_brief_validates_from_orm_like_attributes() -> None:
    orm_like = SimpleNamespace(
        id=uuid4(),
        conversation_id=uuid4(),
        title="Memory Management",
        summary_brief="Postgres + Qdrant + Redis (Turn #1).",
        structured_facts={"decisions_approvals": ["Use Topic Buckets v2"]},
        turn_count=3,
        last_turn_index=4,
        is_active=True,
        is_current_focus=True,
        version=2,
        last_touched_at=None,
    )
    brief = TopicBrief.model_validate(orm_like)
    assert brief.title == "Memory Management"
    assert brief.structured_facts == TopicStructuredFacts(
        decisions_approvals=["Use Topic Buckets v2"]
    )
    assert brief.version == 2


def test_summarizer_input_and_write_request_reject_blank_text() -> None:
    hint = DriftHint(
        decision=DriftHintDecision.LLM_DECIDE,
        top_similarity=0.52,
        reason="Ambiguous band.",
    )
    with pytest.raises(ValidationError):
        SummarizerInput(
            turns=[
                TurnToSummarize(
                    turn_index=1,
                    user_query="   ",
                    assistant_answer="Valid reply",
                )
            ],
            drift_hint=hint,
        )

    # Rejects duplicate turn_index inside a batch
    with pytest.raises(ValidationError, match="duplicate turn_index"):
        SummarizerInput(
            turns=[
                TurnToSummarize(turn_index=2, user_query="Q1", assistant_answer="A1"),
                TurnToSummarize(turn_index=2, user_query="Q2", assistant_answer="A2"),
            ],
            drift_hint=hint,
        )

    with pytest.raises(ValidationError):
        MemoryWriteRequest(
            user_id=uuid4(),
            conversation_id=uuid4(),
            turn_index=1,
            assistant_message_id=uuid4(),
            user_query="Valid query",
            assistant_answer="\n\t",
        )


def test_default_prune_budgets_and_protocol_contract() -> None:
    assert DEFAULT_TOPIC_PRUNE_BUDGET.max_k == 2
    assert DEFAULT_TOPIC_PRUNE_BUDGET.min_score == pytest.approx(0.45)
    assert DEFAULT_TOPIC_PRUNE_BUDGET.relative_ratio == pytest.approx(0.65)
    assert DEFAULT_TOPIC_PRUNE_BUDGET.token_budget == 1000

    assert DEFAULT_TURN_PRUNE_BUDGET.max_k == 5
    assert DEFAULT_TURN_PRUNE_BUDGET.min_score == pytest.approx(0.35)
    assert DEFAULT_TURN_PRUNE_BUDGET.relative_ratio == pytest.approx(0.55)
    assert DEFAULT_TURN_PRUNE_BUDGET.token_budget == 300

    req = MemoryReadRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        query="  Back to memory  ",
        route=PipelineRoute.SNAPSHOT,
    )
    assert req.query == "Back to memory"
    assert req.recent_turns_limit == 3

    class _DummyMemoryPort:
        async def read_context(self, request: MemoryReadRequest) -> MemoryReadContext:
            return MemoryReadContext(route=request.route)

        async def record_turn(self, request: MemoryWriteRequest):
            return None

    assert isinstance(_DummyMemoryPort(), ConversationMemoryPort)
    assert TopicCandidate(
        topic_id=uuid4(),
        title="Test",
        similarity_score=0.81,
    ).similarity_score == pytest.approx(0.81)

    write_req = MemoryWriteRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        turn_index=1,
        assistant_message_id=uuid4(),
        user_query="Hi",
        assistant_answer="Hello!",
    )
    assert write_req.compaction_token_threshold == 600
    assert write_req.drift_flush_threshold == pytest.approx(0.55)
    assert not hasattr(write_req, "compaction_batch_size")
