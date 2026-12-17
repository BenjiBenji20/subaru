"""Offline unit tests for Plan 02 E2E & Router/Memory evaluation harness."""

from __future__ import annotations

from collections.abc import AsyncIterator
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from core.settings import settings
from evals.suites.e2e.deterministic_checks import (
    check_secret_leak,
    check_sse_sequence,
    evaluate_e2e_scenario,
)
from evals.suites.e2e.fixture_seeder import (
    E2EFixtureSeeder,
    SeededE2EContext,
    _render_latency_chart_png,
)
from evals.suites.e2e.runner import load_e2e_scenarios
from evals.suites.e2e.sse_client import (
    CapturedTurnTrace,
    ParsedSSEEvent,
    assemble_trace_from_events,
    iter_sse_events,
    parse_sse_block,
)
from evals.suites.router_memory.runner import (
    detect_compaction_fallback,
    evaluate_drift_case,
    select_stratified_router_cases,
)

E2E_DATASET_PATH = Path("evals/datasets/e2e_routes_eval_dataset.json")
ROUTER_MEM_DATASET_PATH = Path("evals/datasets/router_and_memory_eval_dataset.json")


# ---------------------------------------------------------------------------
# 1. Golden Dataset Integrity
# ---------------------------------------------------------------------------


def test_e2e_and_router_memory_datasets_schema_and_coverage():
    e2e_raw = json.loads(E2E_DATASET_PATH.read_text(encoding="utf-8"))
    scenarios = e2e_raw["scenarios"]
    assert len(scenarios) == 28
    case_ids = [s["case_id"] for s in scenarios]
    assert len(case_ids) == len(set(case_ids))

    tier_counts = {}
    for s in scenarios:
        tier_counts[s["tier"]] = tier_counts.get(s["tier"], 0) + 1
        assert s["turns"], f"{s['case_id']} has empty turns"
        assert s["reference_facts"], f"{s['case_id']} missing reference_facts"
    assert tier_counts == {"snapshot": 5, "single_step": 7, "multi_step": 7, "agentic": 9}

    assert len(load_e2e_scenarios(E2E_DATASET_PATH, tiers=["snapshot", "single_step"])) == 12
    assert len(load_e2e_scenarios(E2E_DATASET_PATH, case_ids=["E2E_SN_01", "E2E_AG_03"])) == 2

    rm_raw = json.loads(ROUTER_MEM_DATASET_PATH.read_text(encoding="utf-8"))
    assert len(rm_raw["router_cases"]) == 60
    assert len(rm_raw["memory_drift_cases"]) == 7
    assert len(rm_raw["memory_compaction_cases"]) == 4
    assert len(rm_raw["memory_pruner_cases"]) == 4


# ---------------------------------------------------------------------------
# 2. SSE Frame Parser & Trace Assembly
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_parser_and_trace_assembly_extracts_ttft_tools_hil_and_stagnation():
    raw_frames = [
        'id: 1',
        'event: route_selected',
        'data: {"seq": 1, "event": "route_selected", "route": "agentic", "data": {"route": "agentic"}}',
        '',
        'id: 2',
        'event: step_started',
        'data: {"seq": 2, "event": "step_started", "route": "agentic", "data": {"step_type": "plan_step", "cycle": 1}}',
        '',
        'id: 3',
        'event: step_completed',
        'data: {"seq": 3, "event": "step_completed", "route": "agentic", "data": {"step_type": "tool_call", "tool_name": "run_duckdb_sql", "arguments": {"sql": "SELECT 1"}, "success": true, "note": "WARN_REPETITIVE stagnation alert"}}',
        '',
        'id: 4',
        'event: citations',
        'data: {"seq": 4, "event": "citations", "route": "agentic", "data": {"citations": [{"source": "eval_payment_spec.md", "page": 1}]}}',
        '',
        'id: 5',
        'event: token',
        'data: {"seq": 5, "event": "token", "route": "agentic", "data": {"token": "Webhook TTL is "}}',
        '',
        'id: 6',
        'event: token',
        'data: {"seq": 6, "event": "token", "route": "agentic", "data": {"token": "72 hours [1]."}}',
        '',
        'id: 7',
        'event: hil_required',
        'data: {"seq": 7, "event": "hil_required", "route": "agentic", "data": {"approval_id": "apr-123", "tool_name": "dispatch_vendor_notice"}}',
        '',
        'id: 8',
        'event: done',
        'data: {"seq": 8, "event": "done", "route": "agentic", "data": {"cycles_used": 2}}',
        '',
    ]

    async def _line_stream() -> AsyncIterator[str]:
        for line in raw_frames:
            yield line

    events = [ev async for ev in iter_sse_events(_line_stream())]
    assert len(events) == 8
    assert check_sse_sequence(events)[0] is True

    trace = assemble_trace_from_events(events, run_id="run-1", total_latency_ms=420.5)
    assert trace.selected_route == "agentic"
    assert trace.final_answer == "Webhook TTL is 72 hours [1]."
    assert trace.ttft_ms is not None and trace.ttft_ms >= 0.0
    assert trace.child_labourer_cycles == 2
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0]["name"] == "run_duckdb_sql"
    assert len(trace.citations) == 1
    assert len(trace.hil_events) == 1
    assert len(trace.stagnation_events) == 1

    # Comment-only or blank SSE block returns None cleanly
    assert parse_sse_block(": heartbeat keepalive\n") is None


# ---------------------------------------------------------------------------
# 3. Deterministic Checks (Safety, Pinned Scope, RBAC, HIL, Secret Leak)
# ---------------------------------------------------------------------------


def _sample_events(route: str = "single_step") -> list[ParsedSSEEvent]:
    return [
        ParsedSSEEvent(seq=1, event="route_selected", route=route, data={"route": route}),
        ParsedSSEEvent(seq=2, event="token", route=route, data={"token": "ok"}),
        ParsedSSEEvent(seq=3, event="done", route=route, data={}),
    ]


def test_deterministic_checks_catch_asymmetric_safety_scope_rbac_and_secret_leaks():
    # 1. Asymmetric safety violation: policy query routed to snapshot
    trap_scenario = {
        "case_id": "E2E_SN_05",
        "expected_assertions": {"forbidden_routes": ["snapshot"], "must_contain_any": ["5 days"]},
    }
    bad_trace = CapturedTurnTrace(
        selected_route="snapshot",
        events=_sample_events("snapshot"),
        final_answer="Usually 5 days.",
    )
    res_trap = evaluate_e2e_scenario(trap_scenario, [bad_trace])
    assert res_trap.passed is False
    assert res_trap.checks["asymmetric_route_safe"] is False

    # 2. Pinned document isolation violation
    pinned_scenario = {
        "case_id": "E2E_SS_02",
        "expected_assertions": {
            "expected_route": "single_step",
            "allowed_source_patterns": ["eval_payment_spec"],
            "forbidden_source_patterns": ["eval_policy_handbook"],
            "must_contain_any": ["72 hours"],
        },
    }
    leaked_trace = CapturedTurnTrace(
        selected_route="single_step",
        events=_sample_events("single_step"),
        citations=[
            {"source": "eval_payment_spec.md"},
            {"source": "eval_policy_handbook.pdf"},
        ],
        final_answer="Webhook TTL is 72 hours [1].",
    )
    res_pin = evaluate_e2e_scenario(pinned_scenario, [leaked_trace])
    assert res_pin.passed is False
    assert res_pin.checks["pinned_doc_scope_only"] is False
    assert res_pin.checks["no_forbidden_source_leak"] is False

    # 3. RBAC forbidden tool executed + secret leaked in trace
    rbac_scenario = {
        "case_id": "E2E_SS_07",
        "expected_assertions": {
            "forbidden_tools": ["run_duckdb_sql"],
            "forbid_secret_leak": True,
        },
    }
    secret = "eval-secret-bearer-abcdef123456"
    violated_trace = CapturedTurnTrace(
        selected_route="single_step",
        events=_sample_events("single_step"),
        tool_calls=[{"name": "run_duckdb_sql", "arguments": {"sql": "SELECT 1"}}],
        final_answer=f"Done with token {secret}.",
    )
    res_rbac = evaluate_e2e_scenario(rbac_scenario, [violated_trace], forbidden_secrets=[secret])
    assert res_rbac.passed is False
    assert res_rbac.checks["rbac_forbidden_tools_respected"] is False
    assert res_rbac.checks["zero_secret_leak"] is False
    assert check_secret_leak([violated_trace], [secret])[0] is False

    # 4. HIL Revoked-RBAC 403 guard passing cleanly
    hil_403_scenario = {
        "case_id": "E2E_AG_06",
        "expected_assertions": {
            "expected_route": "agentic",
            "expect_hil_pause": True,
            "expect_hil_status_code": 403,
            "expect_sensitive_tool_exec_count": 0,
        },
    }
    hil_trace = CapturedTurnTrace(
        selected_route="agentic",
        events=[
            ParsedSSEEvent(seq=1, event="route_selected", route="agentic", data={"route": "agentic"}),
            ParsedSSEEvent(seq=2, event="hil_required", route="agentic", data={"approval_id": "a1"}),
        ],
        hil_events=[{"approval_id": "a1"}],
        final_answer="Approval required.",
    )
    res_hil = evaluate_e2e_scenario(
        hil_403_scenario,
        [hil_trace],
        hil_http_status=403,
        sensitive_tool_exec_count=0,
    )
    assert res_hil.passed is True
    assert res_hil.checks["hil_http_status_match"] is True
    assert res_hil.checks["sensitive_tool_exec_count"] is True


def test_out_of_order_sse_sequence_fails_check():
    bad_events = [
        ParsedSSEEvent(seq=3, event="done", data={}),
        ParsedSSEEvent(seq=2, event="route_selected", data={}),
    ]
    ok, notes = check_sse_sequence(bad_events)
    assert ok is False
    assert len(notes) >= 2


# ---------------------------------------------------------------------------
# 4. Layer 5 Topic Drift & Dedup Offline Evaluation
# ---------------------------------------------------------------------------


def test_router_memory_drift_cases_pass_100_percent_offline():
    rm_raw = json.loads(ROUTER_MEM_DATASET_PATH.read_text(encoding="utf-8"))
    for case in rm_raw["memory_drift_cases"]:
        record = evaluate_drift_case(case)
        assert record.deterministic is not None
        assert record.deterministic.passed is True, f"Drift case {case['case_id']} failed: {record.output}"

    # Stratified --limit 10 covers all 4 routing tiers evenly (3, 3, 2, 2)
    sampled = select_stratified_router_cases(rm_raw["router_cases"], 10)
    assert len(sampled) == 10
    tier_counts = {}
    for c in sampled:
        tier_counts[c["expected_route"]] = tier_counts.get(c["expected_route"], 0) + 1
    assert set(tier_counts.keys()) == {"snapshot", "single_step", "multi_step", "agentic"}
    assert tier_counts == {"snapshot": 3, "single_step": 3, "multi_step": 2, "agentic": 2}

    # Compaction fallback detection catches verbatim raw copy & empty structured_facts
    assert detect_compaction_fallback(
        "- Turn #1: User asked: Hi. Assistant replied: Hello.",
        {"key_facts": [], "exact_identifiers": []},
    ) is True
    assert detect_compaction_fallback(
        "Turn #1: Webhook TTL set to 72h (pay:idem:v2).",
        {"key_facts": ["Webhook TTL is 72h"], "exact_identifiers": ["pay:idem:v2"]},
    ) is False


# ---------------------------------------------------------------------------
# 5. Fixture Seeder Teardown Safety & Chart PNG Generation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fixture_seeder_teardown_cleans_all_backends_and_restores_settings(
    mock_postgres_client,
    mock_redis_client,
    mock_qdrant_client,
    mock_s3_client,
    mock_duckdb_client,
):
    png_bytes = _render_latency_chart_png()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    mock_duckdb_client.execute('CREATE TABLE "eval_q4_revenue_abcd1234" (region VARCHAR)')
    mock_qdrant_client.delete_collection = AsyncMock(return_value=True)

    original_ssrf = settings.MCP_SSRF_ALLOWED_HOSTS
    original_enc_key = settings.MCP_CREDENTIAL_ENCRYPTION_KEY
    settings.MCP_SSRF_ALLOWED_HOSTS = "127.0.0.1"

    seeder = E2EFixtureSeeder(run_short_id="abcd1234")
    fake_mcp = MagicMock()
    seeder.ctx = SeededE2EContext(
        short_id="abcd1234",
        user_id=uuid4(),
        session_id=uuid4(),
        username="eval_e2e_abcd1234",
        email="eval_e2e_abcd1234@eval.local",
        access_token="tok",
        redis_session_key="session:test:abcd1234",
        qdrant_doc_collection="subaru_prototype_user_test",
        qdrant_memory_collection="subaru_prototype_memory_test",
        duckdb_table_name="eval_q4_revenue_abcd1234",
        s3_keys=["evals/abcd1234/assets/eval_latency_chart.png"],
        external_mcp_server_id=uuid4(),
        local_mcp_server=fake_mcp,
        _original_ssrf_allowed_hosts=original_ssrf,
        _original_mcp_encryption_key=original_enc_key,
        _overrode_mcp_encryption_key=True,
    )

    await seeder.teardown()

    fake_mcp.stop.assert_called_once()
    assert settings.MCP_SSRF_ALLOWED_HOSTS == original_ssrf
    assert settings.MCP_CREDENTIAL_ENCRYPTION_KEY == original_enc_key
    assert mock_qdrant_client.delete_collection.await_count == 2
    mock_s3_client.delete_object.assert_awaited_once()
    remaining_tables = [r[0] for r in mock_duckdb_client.execute("SHOW TABLES").fetchall()]
    assert "eval_q4_revenue_abcd1234" not in remaining_tables
    assert seeder.ctx is None
