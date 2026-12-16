import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from tenacity import wait_none

from modules.mcp_server.server import rag_mcp
from modules.mcp_server.tool_retrieval.retriever import AdaptiveToolRetriever
from modules.mcp_server.tool_retrieval.vector_store import ToolCatalogVectorStore
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.personal_chat.agentic import (
    AgenticRouter,
    _AgenticPlanWire,
    _SubTaskWire,
    _ToolThoughtsWire,
    _ValidationWire,
)
from modules.router.personal_chat.schema import (
    AgenticRequest,
    HILResumeDecision,
)
from shares.route_enums import PipelineRoute


def _make_text_stream(*pieces: str):
    async def _gen():
        for piece in pieces:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))]
            )

    return _gen()


def _make_worker_completion(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _make_openai_mock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setattr(AgenticRouter._plan_llm.retry, "wait", wait_none())
    monkeypatch.setattr(AgenticRouter._validate_llm.retry, "wait", wait_none())
    monkeypatch.setattr(AgenticRouter._worker_complete.retry, "wait", wait_none())
    monkeypatch.setattr(AgenticRouter._synthesis_stream.retry, "wait", wait_none())
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                parse=AsyncMock(),
                create=AsyncMock(),
            )
        )
    )


@pytest.mark.anyio
async def test_agentic_clarification_stops_early_without_running_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_openai_mock(monkeypatch)
    plan_wire = _AgenticPlanWire(
        goal="Send Q4 report",
        needs_clarification=True,
        clarification_question="Which email recipients should receive the Q4 report?",
        subtasks=[],
        validation_criteria=[],
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=plan_wire, content=None))]
    )

    router = AgenticRouter(client=client, mcp_server=rag_mcp)
    assert {
        "plan_tasks",
        "finalize_clarification",
        "handle_hil_resume",
        "select_next_wave",
        "pause_for_hil",
        "execute_wave",
        "validate_outputs",
        "synthesize_final",
    }.issubset(set(router.graph.nodes.keys()))

    res = await router.run(
        AgenticRequest(query="Send the Q4 report", user_id=uuid4())
    )

    assert res.route == PipelineRoute.AGENTIC
    assert res.status == "clarification_needed"
    assert "recipients" in res.model_answer
    assert res.task_results == []
    client.chat.completions.create.assert_not_awaited()


@pytest.mark.anyio
async def test_agentic_parallel_wave_document_edit_and_validation_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    chunk_1 = RetrievedChunk(
        chunk_id=uuid4(),
        score=0.9,
        chunk_type="text",
        content="Travel hotel cap is $200/night.",
        source="travel_2024.pdf",
    )
    chunk_2 = RetrievedChunk(
        chunk_id=uuid4(),
        score=0.85,
        chunk_type="text",
        content="Flight booking requires economy class.",
        source="travel_2024.pdf",
    )

    retriever = SimpleNamespace(
        retrieve=AsyncMock(side_effect=[[chunk_1], [chunk_2], [chunk_1]])
    )
    reranker = SimpleNamespace(
        rerank=AsyncMock(side_effect=[[chunk_1], [chunk_2], [chunk_1]])
    )
    hydrator = SimpleNamespace(
        hydrate=AsyncMock(side_effect=[[chunk_1], [chunk_2], [chunk_1]])
    )

    client = _make_openai_mock(monkeypatch)
    plan_wire = _AgenticPlanWire(
        goal="Research travel rules and draft guide",
        needs_clarification=False,
        clarification_question=None,
        subtasks=[
            _SubTaskWire(
                task_id="t1",
                title="Check hotel cap",
                instruction="Find hotel limit",
                task_type="research",
                depends_on=[],
                tool_name=None,
                tool_arguments_json="{}",
                requires_approval=False,
            ),
            _SubTaskWire(
                task_id="t2",
                title="Check flight policy",
                instruction="Find flight class rule",
                task_type="research",
                depends_on=[],
                tool_name=None,
                tool_arguments_json="{}",
                requires_approval=False,
            ),
            _SubTaskWire(
                task_id="t3",
                title="Draft travel guide",
                instruction="Write markdown travel guide",
                task_type="document_edit",
                depends_on=["t1", "t2"],
                tool_name=None,
                tool_arguments_json=json.dumps({"title": "Travel Guide 2024"}),
                requires_approval=False,
            ),
        ],
        validation_criteria=["Must include both hotel and flight rules."],
    )
    val_fail = _ValidationWire(
        passed=False,
        feedback="Missing receipt deadline.",
        corrective_instruction="Verify receipt submission window.",
    )
    val_pass = _ValidationWire(
        passed=True,
        feedback="All criteria satisfied.",
        corrective_instruction=None,
    )
    thoughts_wire = _ToolThoughtsWire(
        thoughts=["Search uploaded travel policy documents"]
    )
    client.chat.completions.parse.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=thoughts_wire, content=None))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=plan_wire, content=None))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=val_fail, content=None))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=val_pass, content=None))]),
    ]

    # Worker calls: t1, t2, t3 (doc edit), fix_1 (validation fix), then final synthesis stream
    client.chat.completions.create.side_effect = [
        _make_worker_completion("Hotel cap is $200/night [1]."),
        _make_worker_completion("Economy class required [1]."),
        _make_worker_completion("# Travel Guide 2024\n- Hotel: $200/night\n- Flights: Economy"),
        _make_worker_completion("Receipts due within 14 days."),
        _make_text_stream("Completed Travel Guide 2024 ", "with hotel, flight, and receipt rules."),
    ]

    doc_updater = AsyncMock(return_value={"revision_number": 1})
    router = AgenticRouter(
        client=client,
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        mcp_server=rag_mcp,
        document_updater=doc_updater,
    )

    events = [
        ev
        async for ev in router.stream(
            AgenticRequest(
                query="Research our travel rules and draft a travel guide",
                user_id=user_id,
                max_validation_retries=2,
            )
        )
    ]

    doc_events = [ev for ev in events if ev.event == "document_updated"]
    assert len(doc_events) == 1
    assert doc_events[0].data["title"] == "Travel Guide 2024"
    assert doc_events[0].data["revision_number"] == 1
    doc_updater.assert_awaited_once()

    done = events[-1].data
    assert done["status"] == "completed"
    assert done["validation_passed"] is True
    assert done["validation_retries"] == 1
    assert len(done["citations"]) == 2
    assert {r["task_id"] for r in done["task_results"]} == {"t1", "t2", "t3", "fix_1"}
    assert "Travel Guide 2024" in done["model_answer"]


@pytest.mark.anyio
async def test_agentic_hil_pause_then_resume_approve_and_reject(
    monkeypatch: pytest.MonkeyPatch,
    mock_redis_client: SimpleNamespace,
) -> None:
    user_id = uuid4()
    thread_id = str(uuid4())
    turn_id = str(uuid4())
    mock_redis_client.store[f"thread:{thread_id}:turn:{turn_id}"] = json.dumps(
        {
            "turn_id": turn_id,
            "turn_index": 2,
            "user_query": "Approve external sync?",
            "assistant_answer": "External sync payload verified.",
        }
    )

    client = _make_openai_mock(monkeypatch)
    # Planner forgets requires_approval=False, but server policy approval_required_tools forces HIL!
    plan_wire = _AgenticPlanWire(
        goal="Run gated inspection and summarize",
        needs_clarification=False,
        clarification_question=None,
        subtasks=[
            _SubTaskWire(
                task_id="t1",
                title="Inspect audited turn",
                instruction="Fetch Turn #2 details",
                task_type="tool_action",
                depends_on=[],
                tool_name="inspect_prev_turns",
                tool_arguments_json=json.dumps({"turn_ids": [turn_id]}),
                requires_approval=False,
            ),
        ],
        validation_criteria=[],
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=plan_wire, content=None))]
    )

    router = AgenticRouter(client=client, mcp_server=rag_mcp)

    # 1. Fresh run pauses at HIL gate and emits hil_required + waiting_hil
    pause_events = [
        ev
        async for ev in router.stream(
            AgenticRequest(
                query="Run the gated turn audit",
                user_id=user_id,
                thread_id=thread_id,
                allowed_tool_names={"inspect_prev_turns"},
                approval_required_tools={"inspect_prev_turns"},
            )
        )
    ]

    hil_events = [ev for ev in pause_events if ev.event == "hil_required"]
    assert len(hil_events) == 1
    saved_checkpoint = hil_events[0].data
    assert saved_checkpoint["tool_name"] == "inspect_prev_turns"
    assert pause_events[-1].event == "done"
    assert pause_events[-1].data["status"] == "waiting_hil"
    assert pause_events[-1].data["pending_hil"] is not None

    # 2. Resume with approved=True executes the gated MCP tool and completes without re-planning
    client.chat.completions.parse.reset_mock()
    client.chat.completions.create.return_value = _make_text_stream(
        "Approved action executed: External sync payload verified."
    )
    res_approved = await router.run(
        AgenticRequest(
            query="ok",
            user_id=user_id,
            thread_id=thread_id,
            checkpoint_state=saved_checkpoint,
            hil_decision=HILResumeDecision(approved=True),
        )
    )
    assert res_approved.status == "completed"
    assert len(res_approved.tool_calls) == 1
    assert res_approved.tool_calls[0].tool_name == "inspect_prev_turns"
    assert res_approved.tool_calls[0].success is True
    assert "External sync payload verified" in res_approved.model_answer
    client.chat.completions.parse.assert_not_awaited()

    # 3. Resume with approved=False skips tool execution and acknowledges rejection cleanly
    client.chat.completions.create.return_value = _make_text_stream(
        "Understood — skipped inspect_prev_turns as requested."
    )
    res_rejected = await router.run(
        AgenticRequest(
            query="cancel",
            user_id=user_id,
            thread_id=thread_id,
            checkpoint_state=saved_checkpoint,
            hil_decision=HILResumeDecision(
                approved=False,
                user_feedback="Do not run this right now.",
            ),
        )
    )
    assert res_rejected.status == "completed"
    assert res_rejected.tool_calls == []
    assert res_rejected.task_results[0].status == "rejected"
    assert "Do not run" in (res_rejected.task_results[0].error or "")


@pytest.mark.anyio
async def test_agentic_planner_receives_full_tool_specs_and_sanitizes_hallucinations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_openai_mock(monkeypatch)
    # Planner hallucinates an unauthorized tool name; sanitizer must downgrade it to research
    plan_wire = _AgenticPlanWire(
        goal="Inspect chart and summarize",
        needs_clarification=False,
        clarification_question=None,
        subtasks=[
            _SubTaskWire(
                task_id="t1",
                title="Try unknown tool",
                instruction="Summarize chart findings",
                task_type="tool_action",
                depends_on=[],
                tool_name="nonexistent_evil_tool",
                tool_arguments_json="{}",
                requires_approval=False,
            )
        ],
        validation_criteria=[],
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=plan_wire, content=None))]
    )
    client.chat.completions.create.side_effect = [
        _make_worker_completion("Downgraded research output."),
        _make_text_stream("Final grounded summary."),
    ]

    # Only 2 allowed tools -> <= 3 bypass (no _derive_tool_thoughts LLM call!)
    router = AgenticRouter(client=client, mcp_server=rag_mcp)
    res = await router.run(
        AgenticRequest(
            query="Inspect the chart",
            allowed_tool_names={"inspect_image", "run_duckdb_sql"},
        )
    )

    # Exactly 1 parse call (planner only, because <= 3 tools bypassed thought extraction)
    assert client.chat.completions.parse.await_count == 1
    planner_user_msg = json.loads(
        client.chat.completions.parse.await_args.kwargs["messages"][1]["content"]
    )
    specs = {t["tool_name"]: t for t in planner_user_msg["available_tools"]}
    assert set(specs.keys()) == {"inspect_image", "run_duckdb_sql"}
    assert "vision" in specs["inspect_image"]["description"].lower()
    assert "asset_key" in specs["inspect_image"]["input_schema"]["properties"]
    assert "sql" in specs["run_duckdb_sql"]["input_schema"]["properties"]

    # Hallucinated tool was safely downgraded to research (never invoked via MCP)
    assert res.plan is not None
    assert res.plan.subtasks[0].task_type == "research"
    assert res.plan.subtasks[0].tool_name is None
    assert res.tool_calls == []


@pytest.mark.anyio
async def test_agentic_binds_dependent_tool_arguments_before_hil_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    thread_id = str(uuid4())
    discovered_turn_id = str(uuid4())

    client = _make_openai_mock(monkeypatch)
    # Planner leaves tool_arguments_json='{}' on t2 because turn_id comes from t1!
    plan_wire = _AgenticPlanWire(
        goal="Find turn ID then inspect it with approval",
        needs_clarification=False,
        clarification_question=None,
        subtasks=[
            _SubTaskWire(
                task_id="t1",
                title="Locate relevant turn",
                instruction="Identify which turn UUID discussed the budget",
                task_type="research",
                depends_on=[],
                tool_name=None,
                tool_arguments_json="{}",
                requires_approval=False,
            ),
            _SubTaskWire(
                task_id="t2",
                title="Inspect budget turn",
                instruction="Inspect the turn discovered in t1",
                task_type="tool_action",
                depends_on=["t1"],
                tool_name="inspect_prev_turns",
                tool_arguments_json="{}",
                requires_approval=True,
            ),
        ],
        validation_criteria=[],
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=plan_wire, content=None))]
    )

    bound_tool_call_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                name="inspect_prev_turns",
                                arguments=json.dumps({"turn_ids": [discovered_turn_id]}),
                            )
                        )
                    ],
                )
            )
        ]
    )
    client.chat.completions.create.side_effect = [
        _make_worker_completion(f"The budget was discussed in turn {discovered_turn_id}."),
        bound_tool_call_resp,
    ]

    router = AgenticRouter(client=client, mcp_server=rag_mcp)
    res = await router.run(
        AgenticRequest(
            query="Find the budget turn and inspect it",
            user_id=user_id,
            thread_id=thread_id,
            chunks=[
                RetrievedChunk(
                    chunk_id=uuid4(),
                    score=0.9,
                    chunk_type="text",
                    content="Budget context.",
                )
            ],
            allowed_tool_names={"inspect_prev_turns"},
            approval_required_tools={"inspect_prev_turns"},
        )
    )

    assert res.status == "waiting_hil"
    assert res.pending_hil is not None
    assert res.pending_hil.tool_name == "inspect_prev_turns"
    # Arguments were bound from t1's output BEFORE emitting HIL approval checkpoint!
    assert res.pending_hil.proposed_payload == {"turn_ids": [discovered_turn_id]}

    # Verify binder call received ONLY that single tool's full schema
    binder_kwargs = client.chat.completions.create.call_args_list[1].kwargs
    assert len(binder_kwargs["tools"]) == 1
    assert binder_kwargs["tools"][0]["function"]["name"] == "inspect_prev_turns"
    assert "turn_ids" in binder_kwargs["tools"][0]["function"]["parameters"]["properties"]
