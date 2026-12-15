import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from openai import APITimeoutError, BadRequestError, RateLimitError
from openai.lib._pydantic import to_strict_json_schema
from tenacity import wait_none

from modules.model_memory.personal_chat.schema import (
    DriftHint,
    DriftHintDecision,
    SummarizerInput,
    TopicAction,
    TopicCandidate,
    TopicStructuredFacts,
    TurnToSummarize,
)
from modules.model_memory.personal_chat.summarizer import (
    MemorySummarizerEngine,
    _StructuredFactsWire,
    _SummarizerLLMResponse,
    _SYSTEM_INSTRUCTION,
    _TurnSummaryWire,
)


def _make_wire_facts(**overrides: list[str]) -> _StructuredFactsWire:
    base = {
        "key_facts": [],
        "preferences_rules": [],
        "decisions_approvals": [],
        "open_items": [],
        "exact_identifiers": [],
        "superseded_facts": [],
        "active_artifacts": [],
    }
    base.update(overrides)
    return _StructuredFactsWire(**base)


def _make_parsed_completion(
    parsed: _SummarizerLLMResponse | None,
    content: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=content))]
    )


def _make_raw_completion(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_timeout_error() -> APITimeoutError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return APITimeoutError(request=req)


def _make_rate_limit_error() -> RateLimitError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return RateLimitError("429", response=httpx.Response(429, request=req), body=None)


def _make_bad_request_error() -> BadRequestError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return BadRequestError(
        "json_schema not supported",
        response=httpx.Response(400, request=req),
        body=None,
    )


@pytest.fixture
def mock_client(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    parse_mock = AsyncMock()
    create_mock = AsyncMock()
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(parse=parse_mock, create=create_mock)
        )
    )
    monkeypatch.setattr(MemorySummarizerEngine._parse_structured.retry, "wait", wait_none())
    monkeypatch.setattr(MemorySummarizerEngine._chat_json_fallback.retry, "wait", wait_none())
    return client


@pytest.fixture
def engine(mock_client: SimpleNamespace) -> MemorySummarizerEngine:
    return MemorySummarizerEngine(client=mock_client, model_name="test-model")


def _make_candidate(title: str, *, is_focus: bool = False) -> TopicCandidate:
    return TopicCandidate(
        topic_id=uuid4(),
        title=title,
        summary_brief=f"- Turn #1: Existing summary for {title}",
        structured_facts=TopicStructuredFacts(key_facts=[f"{title} fact"]),
        is_current_focus=is_focus,
        similarity_score=0.82 if is_focus else 0.55,
        turn_count=2,
    )


def test_wire_schema_is_valid_openai_strict_json_schema_and_prompt_is_compact() -> None:
    strict_schema = to_strict_json_schema(_SummarizerLLMResponse)
    assert strict_schema["additionalProperties"] is False
    assert set(strict_schema["required"]) == set(_SummarizerLLMResponse.model_fields.keys())
    assert '"updated_structured_facts": {' not in _SYSTEM_INSTRUCTION
    assert "Turn #N:" in _SYSTEM_INSTRUCTION


@pytest.mark.asyncio
async def test_summarize_multi_turn_batch_compaction_happy_path(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Memory Management", is_focus=True)
    wire = _SummarizerLLMResponse(
        turn_summaries=[
            _TurnSummaryWire(turn_index=2, summary="Chose Postgres as durable source of truth."),
            _TurnSummaryWire(turn_index=3, summary="Configured Redis 24h TTL and lock key."),
            _TurnSummaryWire(turn_index=4, summary="Added Qdrant hybrid RRF with Dynamic Top-K Pruning."),
        ],
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=str(focus.topic_id),
        topic_title="Memory Management",
        updated_summary_brief=(
            "- Turn #2: Postgres is durable source of truth.\n"
            "- Turn #3: Redis uses 24h TTL + `memory:lock:{conv_id}`.\n"
            "- Turn #4: Qdrant uses hybrid RRF + Dynamic Top-K Pruning."
        ),
        updated_structured_facts=_make_wire_facts(
            key_facts=["Postgres is source of truth"],
            decisions_approvals=["Redis TTL = 24h (Turn #3)"],
            exact_identifiers=["memory:lock:{conv_id}"],
        ),
        secondary_topic_id=None,
        secondary_bridge_note=None,
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(wire)

    result = await engine.summarize(
        SummarizerInput(
            turns=[
                TurnToSummarize(turn_index=2, user_query="Postgres or Redis primary?", assistant_answer="Postgres primary."),
                TurnToSummarize(turn_index=3, user_query="What Redis TTL?", assistant_answer="24h TTL + memory:lock:{conv_id}."),
                TurnToSummarize(turn_index=4, user_query="Use Dynamic Top-K Pruning?", assistant_answer="Yes, reuse DocumentReranker."),
            ],
            candidate_topics=[focus],
            drift_hint=DriftHint(
                decision=DriftHintDecision.UPSERT_ACTIVE,
                recommended_topic_id=focus.topic_id,
                top_similarity=0.84,
                reason="Sticky active topic.",
            ),
        )
    )

    assert mock_client.chat.completions.parse.await_count == 1
    assert mock_client.chat.completions.parse.call_args.kwargs["response_format"] is _SummarizerLLMResponse
    assert result.topic_action == TopicAction.UPSERT_ACTIVE
    assert result.target_topic_id == focus.topic_id
    assert [i.turn_index for i in result.turn_summaries] == [2, 3, 4]
    assert "Turn #3:" in result.updated_summary_brief


@pytest.mark.asyncio
async def test_summarize_backfills_missing_turn_and_drops_unknown_turn_index(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Memory Management", is_focus=True)
    # LLM omitted turn 3 and hallucinated turn 99
    wire = _SummarizerLLMResponse(
        turn_summaries=[
            _TurnSummaryWire(turn_index=2, summary="Decided Postgres primary."),
            _TurnSummaryWire(turn_index=99, summary="Hallucinated turn."),
        ],
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=str(focus.topic_id),
        topic_title="Memory Management",
        updated_summary_brief="- Turn #2: Postgres primary.",
        updated_structured_facts=_make_wire_facts(),
        secondary_topic_id=None,
        secondary_bridge_note=None,
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(wire)

    result = await engine.summarize(
        SummarizerInput(
            turns=[
                TurnToSummarize(turn_index=2, user_query="DB primary?", assistant_answer="Postgres."),
                TurnToSummarize(turn_index=3, user_query="Lock TTL?", assistant_answer="30 seconds."),
            ],
            candidate_topics=[focus],
            drift_hint=DriftHint(
                decision=DriftHintDecision.UPSERT_ACTIVE,
                recommended_topic_id=focus.topic_id,
                top_similarity=0.85,
                reason="Sticky.",
            ),
        )
    )

    assert [i.turn_index for i in result.turn_summaries] == [2, 3]
    assert result.turn_summaries[0].summary == "Decided Postgres primary."
    assert "30 seconds" in result.turn_summaries[1].summary


@pytest.mark.asyncio
async def test_summarize_falls_back_to_json_object_when_provider_rejects_json_schema(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Memory Management", is_focus=True)
    mock_client.chat.completions.parse.side_effect = _make_bad_request_error()
    fenced = "```json\n" + json.dumps(
        {
            "turn_summaries": [
                {"turn_index": 5, "summary": "Switched to debugging mobile 100dvh viewport height."}
            ],
            "topic_action": "create_new",
            "target_topic_id": None,
            "topic_title": "Window Viewport CSS",
            "updated_summary_brief": "- Turn #5: Investigating 100dvh fix for Safari.",
            "updated_structured_facts": {"active_artifacts": ["chat-layout.css"]},
            "secondary_topic_id": None,
            "secondary_bridge_note": None,
        }
    ) + "\n```"
    mock_client.chat.completions.create.return_value = _make_raw_completion(fenced)

    result = await engine.summarize(
        SummarizerInput(
            turns=[
                TurnToSummarize(
                    turn_index=5,
                    user_query="How do I fix mobile viewport height?",
                    assistant_answer="Use 100dvh instead of 100vh in chat-layout.css.",
                )
            ],
            candidate_topics=[focus],
            drift_hint=DriftHint(
                decision=DriftHintDecision.LLM_DECIDE,
                top_similarity=0.22,
                reason="Low similarity.",
            ),
        )
    )

    assert mock_client.chat.completions.parse.await_count == 1
    assert mock_client.chat.completions.create.await_count == 1
    assert result.topic_action == TopicAction.CREATE_NEW
    assert result.target_topic_id is None
    assert result.topic_title == "Window Viewport CSS"


@pytest.mark.asyncio
async def test_summarize_bridge_turn_and_hallucinated_uuid_sanitization(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    topic_a = _make_candidate("Memory Management", is_focus=True)
    topic_b = _make_candidate("Window Viewport", is_focus=False)

    bridge_wire = _SummarizerLLMResponse(
        turn_summaries=[
            _TurnSummaryWire(turn_index=9, summary="Reused Redis lock for viewport saves.")
        ],
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=str(topic_a.topic_id),
        topic_title="Memory Management",
        updated_summary_brief="- Turn #9: Shared Redis lock protects viewport layout saves.",
        updated_structured_facts=_make_wire_facts(),
        secondary_topic_id=str(topic_b.topic_id),
        secondary_bridge_note="Turn #9: Protect viewport layout saves with Redis lock.",
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(bridge_wire)

    bridge_res = await engine.summarize(
        SummarizerInput(
            turns=[
                TurnToSummarize(
                    turn_index=9,
                    user_query="Use Redis lock for viewport saves too.",
                    assistant_answer="Reusing the NX EX lock.",
                )
            ],
            candidate_topics=[topic_a, topic_b],
            drift_hint=DriftHint(
                decision=DriftHintDecision.UPSERT_ACTIVE,
                recommended_topic_id=topic_a.topic_id,
                top_similarity=0.81,
                reason="Sticky.",
            ),
        )
    )
    assert bridge_res.target_topic_id == topic_a.topic_id
    assert bridge_res.secondary_topic_id == topic_b.topic_id

    # Hallucinated UUIDs get sanitized cleanly
    bad_wire = _SummarizerLLMResponse(
        turn_summaries=[_TurnSummaryWire(turn_index=10, summary="Returned to memory.")],
        topic_action=TopicAction.UPSERT_EXISTING,
        target_topic_id=str(uuid4()),
        topic_title="Memory Management",
        updated_summary_brief="- Turn #10: Resumed.",
        updated_structured_facts=_make_wire_facts(),
        secondary_topic_id=str(uuid4()),
        secondary_bridge_note="Bogus.",
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(bad_wire)

    bad_res = await engine.summarize(
        SummarizerInput(
            turns=[TurnToSummarize(turn_index=10, user_query="Back", assistant_answer="Resumed")],
            candidate_topics=[topic_b],
            drift_hint=DriftHint(
                decision=DriftHintDecision.LLM_DECIDE,
                top_similarity=0.50,
                reason="Ambiguous.",
            ),
        )
    )
    assert bad_res.topic_action == TopicAction.CREATE_NEW
    assert bad_res.target_topic_id is None
    assert bad_res.secondary_topic_id is None


@pytest.mark.asyncio
async def test_summarize_retries_and_deterministic_batch_fallback(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Memory Management", is_focus=True)
    ok_wire = _SummarizerLLMResponse(
        turn_summaries=[_TurnSummaryWire(turn_index=3, summary="Recovered after retries.")],
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=str(focus.topic_id),
        topic_title="Memory Management",
        updated_summary_brief="- Turn #3: Recovered.",
        updated_structured_facts=_make_wire_facts(),
        secondary_topic_id=None,
        secondary_bridge_note=None,
    )
    mock_client.chat.completions.parse.side_effect = [
        _make_timeout_error(),
        _make_rate_limit_error(),
        _make_parsed_completion(ok_wire),
    ]

    recovered = await engine.summarize(
        SummarizerInput(
            turns=[TurnToSummarize(turn_index=3, user_query="Retry?", assistant_answer="Yes.")],
            candidate_topics=[focus],
            drift_hint=DriftHint(
                decision=DriftHintDecision.UPSERT_ACTIVE,
                recommended_topic_id=focus.topic_id,
                top_similarity=0.90,
                reason="Sticky.",
            ),
        )
    )
    assert mock_client.chat.completions.parse.await_count == 3
    assert recovered.turn_summaries[0].summary == "Recovered after retries."

    # Multi-turn fallback when retries exhaust
    mock_client.chat.completions.parse.side_effect = _make_timeout_error()
    fallback = await engine.summarize(
        SummarizerInput(
            turns=[
                TurnToSummarize(turn_index=6, user_query="Keep TTL 24h", assistant_answer="Kept 24h."),
                TurnToSummarize(turn_index=7, user_query="Lock 30s?", assistant_answer="Yes 30s."),
            ],
            candidate_topics=[focus],
            drift_hint=DriftHint(
                decision=DriftHintDecision.UPSERT_ACTIVE,
                recommended_topic_id=focus.topic_id,
                top_similarity=0.85,
                reason="Sticky.",
            ),
        )
    )
    assert fallback.topic_action == TopicAction.UPSERT_ACTIVE
    assert [i.turn_index for i in fallback.turn_summaries] == [6, 7]
    assert "- Turn #6:" in fallback.updated_summary_brief
    assert "- Turn #7:" in fallback.updated_summary_brief
