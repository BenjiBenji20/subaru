import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from tenacity import wait_none

from modules.mcp_server.server import rag_mcp
from modules.model_memory.personal_chat.schema import (
    MemoryReadContext,
    MemoryTurnPointer,
    TopicBrief,
)
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.personal_chat.multi_step import MultiStepRouter, _SubQueryPlanWire
from modules.router.personal_chat.schema import MultiStepRequest
from shares.route_enums import PipelineRoute


def _make_text_stream(*pieces: str):
    async def _gen():
        for piece in pieces:
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=piece, tool_calls=None)
                    )
                ]
            )

    return _gen()


def _make_tool_call_stream(tool_id: str, name: str, arguments_json: str):
    async def _gen():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=tool_id,
                                function=SimpleNamespace(
                                    name=name,
                                    arguments=arguments_json,
                                ),
                            )
                        ],
                    )
                )
            ]
        )

    return _gen()


def _make_openai_mock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setattr(MultiStepRouter._plan_subqueries_llm.retry, "wait", wait_none())
    monkeypatch.setattr(MultiStepRouter._create_stream.retry, "wait", wait_none())
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                parse=AsyncMock(),
                create=AsyncMock(),
            )
        )
    )


@pytest.mark.anyio
async def test_multi_step_plans_subqueries_deduplicates_retrieval_and_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_2022 = uuid4()
    doc_2024 = uuid4()
    chunk_2022_id = uuid4()
    chunk_2024_id = uuid4()

    c_2022_low = RetrievedChunk(
        chunk_id=chunk_2022_id,
        document_id=doc_2022,
        score=0.55,
        chunk_type="text",
        content="2022 policy allowed 2 remote days per week.",
        source="policy_2022.pdf",
    )
    c_2022_high = c_2022_low.model_copy(update={"score": 0.85})
    c_2024 = RetrievedChunk(
        chunk_id=chunk_2024_id,
        document_id=doc_2024,
        score=0.91,
        chunk_type="text",
        content="2024 policy increased remote work to 3 days per week.",
        source="policy_2024.pdf",
    )

    retriever = SimpleNamespace(
        retrieve=AsyncMock(side_effect=[[c_2022_low], [c_2022_high, c_2024]])
    )
    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[c_2024, c_2022_high]))
    hydrator = SimpleNamespace(hydrate=AsyncMock(return_value=[c_2024, c_2022_high]))

    openai_client = _make_openai_mock(monkeypatch)
    openai_client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    parsed=_SubQueryPlanWire(
                        sub_queries=[
                            "2022 remote work policy",
                            "2024 remote work policy",
                        ]
                    ),
                    content=None,
                )
            )
        ]
    )
    openai_client.chat.completions.create.return_value = _make_text_stream(
        "Remote days increased ", "from 2 [2] to 3 [1]."
    )

    router = MultiStepRouter(
        client=openai_client,
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        mcp_server=rag_mcp,
    )
    assert {
        "plan_subqueries",
        "retrieve_all",
        "step_generate",
        "execute_tools",
        "finalize",
    }.issubset(set(router.graph.nodes.keys()))

    memory_ctx = MemoryReadContext(
        route=PipelineRoute.MULTI_STEP,
        topic_briefs=[
            TopicBrief(
                id=uuid4(),
                conversation_id=conv_id,
                title="HR Policy Comparison",
                summary_brief="Turn #1: Reviewing policy changes.",
            )
        ],
        relevant_turns=[
            MemoryTurnPointer(turn_id=str(uuid4()), turn_index=1, summary="Turn #1")
        ],
    )

    events = [
        ev
        async for ev in router.stream(
            MultiStepRequest(
                query="Compare the 2022 and 2024 remote work policies",
                user_id=user_id,
                thread_id=str(conv_id),
                memory_context=memory_ctx,
                allowed_tool_names=set(),
            )
        )
    ]

    event_types = [ev.event for ev in events]
    assert event_types == [
        "step_started",   # plan_subqueries
        "step_completed",
        "step_started",   # retrieval
        "step_completed",
        "token",
        "token",
        "citations",
        "done",
    ]
    done = events[-1].data
    assert done["route"] == "multi_step"
    assert done["grounded"] is True
    assert done["sub_queries"] == ["2022 remote work policy", "2024 remote work policy"]
    assert done["model_answer"] == "Remote days increased from 2 [2] to 3 [1]."
    assert len(done["citations"]) == 2
    assert len(done["steps"]) == 2

    # Deduplicated chunk_2022_id kept highest score (0.85) before reranking
    rerank_docs = reranker.rerank.await_args.kwargs["documents"]
    assert len(rerank_docs) == 2
    by_id = {c.chunk_id: c.score for c in rerank_docs}
    assert by_id[chunk_2022_id] == pytest.approx(0.85)


@pytest.mark.anyio
async def test_multi_step_executes_sequential_fastmcp_tools_and_enforces_max_steps(
    monkeypatch: pytest.MonkeyPatch,
    mock_redis_client: SimpleNamespace,
) -> None:
    user_id = uuid4()
    thread_id = str(uuid4())
    turn_id = str(uuid4())
    mock_redis_client.store[f"thread:{thread_id}:turn:{turn_id}"] = json.dumps(
        {
            "turn_id": turn_id,
            "turn_index": 3,
            "user_query": "What was the 2022 cap?",
            "assistant_answer": "2022 travel cap was $150/night.",
            "summary": "2022 travel cap $150/night.",
        }
    )

    openai_client = _make_openai_mock(monkeypatch)
    # Planner raises -> graceful fallback to [query]
    openai_client.chat.completions.parse.side_effect = RuntimeError("planner timeout")
    # Round 1 calls inspect_prev_turns; Round 2 forces synthesis (tools=None because max_steps=1)
    openai_client.chat.completions.create.side_effect = [
        _make_tool_call_stream(
            "ms_1",
            "inspect_prev_turns",
            json.dumps({"turn_ids": [turn_id]}),
        ),
        _make_text_stream("In Turn #3 we recorded the 2022 cap at $150/night."),
    ]

    router = MultiStepRouter(
        client=openai_client,
        retriever=SimpleNamespace(retrieve=AsyncMock(return_value=[])),
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        hydrator=SimpleNamespace(hydrate=AsyncMock(return_value=[])),
        mcp_server=rag_mcp,
    )

    res = await router.run(
        MultiStepRequest(
            query="Cross-check Turn #3 travel cap with 2024 rules",
            user_id=user_id,
            thread_id=thread_id,
            allowed_tool_names={"inspect_prev_turns"},
            max_steps=1,
        )
    )

    assert res.route == PipelineRoute.MULTI_STEP
    assert "$150/night" in res.model_answer
    assert res.sub_queries == ["Cross-check Turn #3 travel cap with 2024 rules"]
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].tool_name == "inspect_prev_turns"
    assert res.tool_calls[0].success is True
    # Final round passed no tools because max_steps=1 was reached
    assert "tools" not in openai_client.chat.completions.create.call_args_list[1].kwargs


@pytest.mark.anyio
async def test_multi_step_recovers_cleanly_from_tool_failure(
    monkeypatch: pytest.MonkeyPatch,
    mock_redis_client: SimpleNamespace,
) -> None:
    openai_client = _make_openai_mock(monkeypatch)
    openai_client.chat.completions.create.side_effect = [
        # Invalid empty turn_ids triggers GuardrailError inside MCP tool
        _make_tool_call_stream("ms_err", "inspect_prev_turns", json.dumps({"turn_ids": []})),
        _make_text_stream("Recovered cleanly after tool error."),
    ]

    router = MultiStepRouter(
        client=openai_client,
        mcp_server=rag_mcp,
    )

    res = await router.run(
        MultiStepRequest(
            query="Check earlier turn",
            user_id=uuid4(),
            thread_id=str(uuid4()),
            chunks=[
                RetrievedChunk(
                    chunk_id=uuid4(),
                    score=0.9,
                    chunk_type="text",
                    content="Pre-hydrated chunk.",
                )
            ],
            allowed_tool_names={"inspect_prev_turns"},
            max_steps=2,
        )
    )

    assert res.model_answer == "Recovered cleanly after tool error."
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].success is False
    assert res.tool_calls[0].error is not None


@pytest.mark.anyio
async def test_multi_step_applies_adaptive_tool_retrieval_with_subqueries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock
    from modules.mcp_server.tool_retrieval.retriever import AdaptiveToolRetriever
    from modules.mcp_server.tool_retrieval.vector_store import ToolCatalogVectorStore

    disabled_store = MagicMock(spec=ToolCatalogVectorStore)
    disabled_store.is_available.return_value = False
    tool_retriever = AdaptiveToolRetriever(
        vector_store=disabled_store,
        bypass_threshold=3,
        max_k=3,
    )

    openai_client = _make_openai_mock(monkeypatch)
    openai_client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    parsed=_SubQueryPlanWire(
                        sub_queries=[
                            "Inspect architecture diagram image in S3",
                            "Run SQL sum aggregation on Excel revenue spreadsheet",
                        ]
                    ),
                    content=None,
                )
            )
        ]
    )
    openai_client.chat.completions.create.return_value = _make_text_stream(
        "Synthesized visual and SQL analysis."
    )

    router = MultiStepRouter(
        client=openai_client,
        retriever=SimpleNamespace(retrieve=AsyncMock(return_value=[])),
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        hydrator=SimpleNamespace(hydrate=AsyncMock(return_value=[])),
        mcp_server=rag_mcp,
        tool_retriever=tool_retriever,
    )
    res = await router.run(
        MultiStepRequest(
            query="Compare the architecture diagram with Q4 Excel revenue totals",
            user_id=uuid4(),
            max_steps=2,
        )
    )

    assert "Synthesized visual and SQL analysis" in res.model_answer
    sent_tools = openai_client.chat.completions.create.await_args.kwargs["tools"]
    # 5 tools in rag_mcp (> 3) pruned via sub_queries to <= 3 matching inspect_image + run_duckdb_sql
    assert 1 <= len(sent_tools) <= 3
    sent_names = {t["function"]["name"] for t in sent_tools}
    assert "inspect_image" in sent_names
    assert "run_duckdb_sql" in sent_names
