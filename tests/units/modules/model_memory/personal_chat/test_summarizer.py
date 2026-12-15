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
)
from modules.model_memory.personal_chat.summarizer import (
    MemorySummarizerEngine,
    _StructuredFactsWire,
    _SummarizerLLMResponse,
    _SYSTEM_INSTRUCTION,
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


def _make_parsed_completion(parsed: _SummarizerLLMResponse | None, content: str | None = None) -> SimpleNamespace:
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
        summary_brief=f"- Existing summary for {title} (Turn #1)",
        structured_facts=TopicStructuredFacts(key_facts=[f"{title} fact"]),
        is_current_focus=is_focus,
        similarity_score=0.82 if is_focus else 0.55,
        turn_count=2,
    )


def test_wire_schema_is_valid_openai_strict_json_schema_and_prompt_is_compact() -> None:
    strict_schema = to_strict_json_schema(_SummarizerLLMResponse)
    assert strict_schema["additionalProperties"] is False
    assert set(strict_schema["required"]) == set(_SummarizerLLMResponse.model_fields.keys())
    # Confirm raw JSON template was removed from the system instruction
    assert '"updated_structured_facts": {' not in _SYSTEM_INSTRUCTION


@pytest.mark.asyncio
async def test_summarize_upsert_active_via_structured_parse(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Memory Management", is_focus=True)
    wire = _SummarizerLLMResponse(
        turn_summary="Decided Redis TTL is 24h with Postgres fallback.",
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=str(focus.topic_id),
        topic_title="Memory Management",
        updated_summary_brief="- Redis TTL 24h + Postgres fallback (Turn #4).",
        updated_structured_facts=_make_wire_facts(
            key_facts=["Postgres is source of truth"],
            decisions_approvals=["Redis TTL = 24h (Turn #4)"],
            exact_identifiers=["memory:lock:{conv_id}"],
        ),
        secondary_topic_id=None,
        secondary_bridge_note=None,
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(wire)

    result = await engine.summarize(
        SummarizerInput(
            turn_index=4,
            user_query="Should Redis expire?",
            assistant_answer="Yes, 24h TTL with Postgres read-through fallback.",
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
    assert result.updated_structured_facts.exact_identifiers == ["memory:lock:{conv_id}"]


@pytest.mark.asyncio
async def test_summarize_falls_back_to_json_object_when_provider_rejects_json_schema(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Memory Management", is_focus=True)
    mock_client.chat.completions.parse.side_effect = _make_bad_request_error()
    fenced = "```json\n" + json.dumps(
        {
            "turn_summary": "Switched to debugging mobile 100dvh viewport height.",
            "topic_action": "create_new",
            "target_topic_id": None,
            "topic_title": "Window Viewport CSS",
            "updated_summary_brief": "- Investigating 100dvh fix for Safari (Turn #5).",
            "updated_structured_facts": {"active_artifacts": ["chat-layout.css"]},
            "secondary_topic_id": None,
            "secondary_bridge_note": None,
        }
    ) + "\n```"
    mock_client.chat.completions.create.return_value = _make_raw_completion(fenced)

    result = await engine.summarize(
        SummarizerInput(
            turn_index=5,
            user_query="How do I fix mobile viewport height?",
            assistant_answer="Use 100dvh instead of 100vh in chat-layout.css.",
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
async def test_summarize_bridge_turn_preserves_valid_secondary_topic(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    topic_a = _make_candidate("Memory Management", is_focus=True)
    topic_b = _make_candidate("Window Viewport", is_focus=False)

    wire = _SummarizerLLMResponse(
        turn_summary="Applied Redis lock pattern to protect viewport saves.",
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=str(topic_a.topic_id),
        topic_title="Memory Management",
        updated_summary_brief="- Shared Redis lock reused for layout saves (Turn #9).",
        updated_structured_facts=_make_wire_facts(),
        secondary_topic_id=str(topic_b.topic_id),
        secondary_bridge_note="Protect viewport layout saves with Redis lock (Turn #9).",
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(wire)

    result = await engine.summarize(
        SummarizerInput(
            turn_index=9,
            user_query="Use the Redis lock from memory for viewport saves too.",
            assistant_answer="Sure, we can reuse the same NX EX lock.",
            candidate_topics=[topic_a, topic_b],
            drift_hint=DriftHint(
                decision=DriftHintDecision.UPSERT_ACTIVE,
                recommended_topic_id=topic_a.topic_id,
                top_similarity=0.81,
                reason="Active focus matched.",
            ),
        )
    )

    assert result.target_topic_id == topic_a.topic_id
    assert result.secondary_topic_id == topic_b.topic_id
    assert result.secondary_bridge_note is not None


@pytest.mark.asyncio
async def test_summarize_sanitizes_hallucinated_uuids(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    real_topic = _make_candidate("Memory Management", is_focus=False)
    wire = _SummarizerLLMResponse(
        turn_summary="Returned to memory discussion.",
        topic_action=TopicAction.UPSERT_EXISTING,
        target_topic_id=str(uuid4()),
        topic_title="Memory Management",
        updated_summary_brief="- Continued memory discussion (Turn #8).",
        updated_structured_facts=_make_wire_facts(),
        secondary_topic_id=str(uuid4()),
        secondary_bridge_note="Bogus link.",
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(wire)

    result = await engine.summarize(
        SummarizerInput(
            turn_index=8,
            user_query="Back to memory.",
            assistant_answer="Resuming memory topic.",
            candidate_topics=[real_topic],
            drift_hint=DriftHint(
                decision=DriftHintDecision.LLM_DECIDE,
                top_similarity=0.55,
                reason="Ambiguous.",
            ),
        )
    )

    assert result.topic_action == TopicAction.CREATE_NEW
    assert result.target_topic_id is None
    assert result.secondary_topic_id is None
    assert result.secondary_bridge_note is None


@pytest.mark.asyncio
async def test_summarize_retries_transient_error_and_recovers(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Memory Management", is_focus=True)
    wire = _SummarizerLLMResponse(
        turn_summary="Confirmed retry recovery.",
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=str(focus.topic_id),
        topic_title="Memory Management",
        updated_summary_brief="- Retry recovery confirmed (Turn #3).",
        updated_structured_facts=_make_wire_facts(),
        secondary_topic_id=None,
        secondary_bridge_note=None,
    )
    mock_client.chat.completions.parse.side_effect = [
        _make_timeout_error(),
        _make_rate_limit_error(),
        _make_parsed_completion(wire),
    ]

    result = await engine.summarize(
        SummarizerInput(
            turn_index=3,
            user_query="Retry test",
            assistant_answer="Recovered cleanly.",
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
    assert result.turn_summary == "Confirmed retry recovery."


@pytest.mark.asyncio
async def test_summarize_exhausted_retries_uses_deterministic_fallback(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Memory Management", is_focus=True)
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(
        None, content="not valid json at all"
    )

    result_with_focus = await engine.summarize(
        SummarizerInput(
            turn_index=6,
            user_query="Keep Redis TTL at 24h",
            assistant_answer="Understood, TTL stays 24 hours.",
            candidate_topics=[focus],
            drift_hint=DriftHint(
                decision=DriftHintDecision.UPSERT_ACTIVE,
                recommended_topic_id=focus.topic_id,
                top_similarity=0.85,
                reason="Sticky.",
            ),
        )
    )

    assert result_with_focus.topic_action == TopicAction.UPSERT_ACTIVE
    assert result_with_focus.target_topic_id == focus.topic_id
    assert "(Turn #6)" in result_with_focus.updated_summary_brief

    mock_client.chat.completions.parse.side_effect = _make_timeout_error()
    result_no_candidates = await engine.summarize(
        SummarizerInput(
            turn_index=1,
            user_query="Design our Phase 1 memory architecture",
            assistant_answer="We can use Lightweight Topic Buckets.",
            candidate_topics=[],
            drift_hint=DriftHint(
                decision=DriftHintDecision.LLM_DECIDE,
                top_similarity=0.0,
                reason="Initial turn.",
            ),
        )
    )

    assert result_no_candidates.topic_action == TopicAction.CREATE_NEW
    assert result_no_candidates.target_topic_id is None
    assert result_no_candidates.topic_title == "Design our Phase 1 memory architecture"
