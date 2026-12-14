from fastmcp.dependencies import Depends, Shared
from redis.asyncio import Redis as AsyncRedis

from modules.mcp_server.dependencies import (
    get_memory_guardrail,
    get_redis_client,
    get_tool_request_scope,
)
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.turn_memory.guardrail import MemoryGuardrail
from modules.mcp_server.turn_memory.repository import TurnMemoryRepository
from modules.mcp_server.turn_memory.schema import InspectPrevTurnsResponse


class TurnMemoryService:
    """Business logic and guardrail enforcement layer for thread-isolated turn inspection."""

    def __init__(
        self,
        repo: TurnMemoryRepository,
        memory_guardrail: MemoryGuardrail | None = None,
        scope: ToolRequestScope | None = None,
    ):
        self._repo = repo
        self._memory_guardrail = memory_guardrail
        self._scope = scope

    async def inspect_prev_turns(
        self,
        turn_ids: list[str],
        thread_id: str | None = None,
    ) -> InspectPrevTurnsResponse:
        """Fetch stored details for specific previous turn IDs within the active thread."""
        guardrail = self._memory_guardrail or MemoryGuardrail()
        validated = guardrail.validate(
            turn_ids=turn_ids,
            thread_id=thread_id,
            scope=self._scope,
        )

        found_by_id = await self._repo.get_turns_from_redis(
            thread_id=validated.thread_id,
            turn_ids=validated.turn_ids,
        )

        turns = [found_by_id[tid] for tid in validated.turn_ids if tid in found_by_id]
        missing = [tid for tid in validated.turn_ids if tid not in found_by_id]

        return InspectPrevTurnsResponse(
            thread_id=validated.thread_id,
            turns=turns,
            missing_turn_ids=missing,
        )


def get_memory_service(
    redis: AsyncRedis = Depends(get_redis_client),
    memory_guardrail: MemoryGuardrail = Shared(get_memory_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> TurnMemoryService:
    """DI provider wiring TurnMemoryService for thread-isolated turn inspection."""
    repo = TurnMemoryRepository(redis=redis)
    return TurnMemoryService(
        repo=repo,
        memory_guardrail=memory_guardrail,
        scope=scope,
    )
