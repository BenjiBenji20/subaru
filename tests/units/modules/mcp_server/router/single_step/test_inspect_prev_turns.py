import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.router.single_step import (
    InspectPrevTurnsResponse,
    MemoryGuardrail,
    SingleStepRepository,
    SingleStepService,
    TurnDetail,
)
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import rag_mcp


@pytest.mark.anyio
class TestInspectPrevTurnsService:
    async def test_returns_found_turns_and_missing_ids_in_order(
        self, mock_redis_client: SimpleNamespace
    ) -> None:
        mock_redis_client.store["thread:thread-1:turn:turn-4"] = json.dumps(
            {
                "turn_id": "turn-4",
                "turn_index": 4,
                "user_query": "Why did APAC dip in Q2?",
                "assistant_answer": "APAC dipped 12% due to Singapore shipping delays.",
                "summary": "Explained Q2 APAC dip (-12%) from Singapore delays.",
            }
        )
        # Malformed payload should be skipped gracefully rather than crashing
        mock_redis_client.store["thread:thread-1:turn:turn-bad"] = "{not-valid-json"

        scope = ToolRequestScope(user_id=uuid4(), thread_id="thread-1")
        service = SingleStepService(
            repo=SingleStepRepository(redis=mock_redis_client),
            memory_guardrail=MemoryGuardrail(max_turns=3),
            scope=scope,
        )

        res = await service.inspect_prev_turns(
            turn_ids=["turn-4", "turn-99", "turn-bad"]
        )

        assert isinstance(res, InspectPrevTurnsResponse)
        assert res.thread_id == "thread-1"
        assert len(res.turns) == 1
        assert res.turns[0] == TurnDetail(
            turn_id="turn-4",
            turn_index=4,
            user_query="Why did APAC dip in Q2?",
            assistant_answer="APAC dipped 12% due to Singapore shipping delays.",
            summary="Explained Q2 APAC dip (-12%) from Singapore delays.",
        )
        assert res.missing_turn_ids == ["turn-99", "turn-bad"]
        mock_redis_client.mget.assert_awaited_once_with(
            [
                "thread:thread-1:turn:turn-4",
                "thread:thread-1:turn:turn-99",
                "thread:thread-1:turn:turn-bad",
            ]
        )

    async def test_blocks_cross_thread_access(
        self, mock_redis_client: SimpleNamespace
    ) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(user_id=user_id, thread_id="thread-owner")
        service = SingleStepService(
            repo=SingleStepRepository(redis=mock_redis_client),
            memory_guardrail=MemoryGuardrail(),
            scope=scope,
        )

        with pytest.raises(GuardrailError, match="Cross-thread"):
            await service.inspect_prev_turns(
                turn_ids=["turn-1"],
                thread_id="thread-other",
            )


@pytest.mark.anyio
class TestInspectPrevTurnsMCPTool:
    async def test_tool_registered_and_executes_end_to_end(
        self, mock_redis_client: SimpleNamespace
    ) -> None:
        mock_redis_client.store["thread:thread-7:turn:turn-2"] = json.dumps(
            {
                "turn_id": "turn-2",
                "turn_index": 2,
                "user_query": "Which table holds Q3 sales?",
                "assistant_answer": "Use regional_sales_q3.",
            }
        )

        async with Client(rag_mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert "inspect_prev_turns" in tools
            tool = tools["inspect_prev_turns"]
            assert "single_step" not in (tool.description or "").lower()
            assert tool.output_schema is not None
            tags = set((tool.meta or {}).get("fastmcp", {}).get("tags", []))
            assert {"single_step", "multi_step", "agentic"}.issubset(tags)

            async with tool_request_scope(
                ToolRequestScope(user_id=uuid4(), thread_id="thread-7")
            ):
                result = await client.call_tool(
                    "inspect_prev_turns",
                    {"turn_ids": ["turn-2", "turn-missing"]},
                )

        parsed = InspectPrevTurnsResponse.model_validate(result.structured_content)
        assert parsed.thread_id == "thread-7"
        assert len(parsed.turns) == 1
        assert parsed.turns[0].turn_id == "turn-2"
        assert parsed.turns[0].assistant_answer == "Use regional_sales_q3."
        assert parsed.missing_turn_ids == ["turn-missing"]

    async def test_tool_blocks_cross_thread_spoofing_in_scope(
        self, mock_redis_client: SimpleNamespace
    ) -> None:
        async with Client(rag_mcp) as client:
            async with tool_request_scope(
                ToolRequestScope(user_id=uuid4(), thread_id="thread-a")
            ):
                with pytest.raises(ToolError, match="Cross-thread"):
                    await client.call_tool(
                        "inspect_prev_turns",
                        {"turn_ids": ["turn-1"], "thread_id": "thread-b"},
                    )
