import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import BadRequestError
from tenacity import wait_none

from core.settings import settings
import modules.router.personal_chat.query_router as qr_mod
from modules.router.personal_chat.query_router import QueryRouter, _RoutingLLMResponse
from modules.router.personal_chat.schema import RoutingRequest
from shares.route_enums import PipelineRoute


def _make_mock_client(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setattr(QueryRouter._classify_llm.retry, "wait", wait_none())
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                parse=AsyncMock(),
                create=AsyncMock(),
            )
        )
    )


def test_project_root_resolves_repo_root_and_loads_greetings_wordlist() -> None:
    expected_root = Path(__file__).resolve().parents[5]
    assert qr_mod._PROJECT_ROOT == expected_root
    greetings_file = qr_mod._PROJECT_ROOT / "public" / "greetings.txt"
    assert greetings_file.exists()
    assert len(qr_mod.GREETINGS_SET) > 100
    assert {"hi", "hello", "good morning"}.issubset(qr_mod.GREETINGS_SET)


def test_get_greetings_path_respects_settings_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom = tmp_path / "custom_greetings.txt"
    custom.write_text("ahoy\nyo-ho\n", encoding="utf-8")
    monkeypatch.setattr(settings, "GREETINGS_FILE_PATH", str(custom))

    resolved = qr_mod.get_greetings_path()
    assert resolved == custom
    assert qr_mod.load_greetings(resolved) == {"ahoy", "yo-ho"}


@pytest.mark.anyio
async def test_hil_lock_bypasses_greeting_fast_path_and_routes_to_agentic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_mock_client(monkeypatch)
    router = QueryRouter(client=client)

    decision = await router.classify(
        RoutingRequest(query="ok!", has_pending_hil=True)
    )

    assert decision.route == PipelineRoute.AGENTIC
    assert decision.confidence == 1.0
    assert decision.reason == "active_hil_resume"
    assert decision.fallback_used is False
    client.chat.completions.parse.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("greeting", ["", "   ", "Hello!!!", "Good morning?"])
async def test_greeting_and_empty_fast_path_skips_llm(
    monkeypatch: pytest.MonkeyPatch,
    greeting: str,
) -> None:
    client = _make_mock_client(monkeypatch)
    router = QueryRouter(client=client)

    decision = await router.classify(RoutingRequest(query=greeting))

    assert decision.route == PipelineRoute.SNAPSHOT
    assert decision.confidence == 1.0
    assert decision.fallback_used is False
    client.chat.completions.parse.assert_not_awaited()


@pytest.mark.anyio
async def test_structured_output_classification_and_stream_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_mock_client(monkeypatch)
    parsed = _RoutingLLMResponse(
        route=PipelineRoute.MULTI_STEP,
        confidence=0.92,
        reason="Comparing two policy revisions requires multi-doc synthesis.",
        needs_clarification=False,
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=None))]
    )
    router = QueryRouter(client=client)

    decision = await router.classify(
        RoutingRequest(
            query="Compare the 2022 and 2024 remote work policies",
            focus_topic_title="HR Policies",
            has_pinned_documents=True,
        )
    )

    assert decision.route == PipelineRoute.MULTI_STEP
    assert decision.confidence == pytest.approx(0.92)
    assert decision.fallback_used is False
    ev = QueryRouter.to_stream_event(decision)
    assert ev.event == "route_selected"
    assert ev.route == PipelineRoute.MULTI_STEP
    assert ev.data["route"] == "multi_step"


@pytest.mark.anyio
async def test_low_confidence_snapshot_escalates_to_single_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_mock_client(monkeypatch)
    parsed = _RoutingLLMResponse(
        route=PipelineRoute.SNAPSHOT,
        confidence=0.52,
        reason="Might be general knowledge.",
        needs_clarification=False,
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=None))]
    )
    router = QueryRouter(client=client, min_snapshot_confidence=0.70)

    decision = await router.classify("What is our travel reimbursement cap?")

    assert decision.route == PipelineRoute.SINGLE_STEP
    assert decision.fallback_used is True
    assert "low_confidence_snapshot_escalated" in decision.reason


@pytest.mark.anyio
async def test_bad_request_falls_back_to_json_object_and_error_falls_back_to_single_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_mock_client(monkeypatch)
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    client.chat.completions.parse.side_effect = BadRequestError(
        "json_schema unsupported",
        response=httpx.Response(400, request=req),
        body=None,
    )
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "route": "agentic",
                            "confidence": 0.95,
                            "reason": "Requires drafting a doc and emailing.",
                            "needs_clarification": False,
                        }
                    )
                )
            )
        ]
    )
    router = QueryRouter(client=client)

    decision = await router.classify("Draft the onboarding guide and email HR")
    assert decision.route == PipelineRoute.AGENTIC
    assert decision.fallback_used is False
    client.chat.completions.create.assert_awaited_once()

    # Runtime failure -> safe fallback to single_step
    client.chat.completions.parse.side_effect = RuntimeError("provider down")
    fallback = await router.classify("Check Q3 revenue")
    assert fallback.route == PipelineRoute.SINGLE_STEP
    assert fallback.fallback_used is True
    assert fallback.confidence == 0.0
