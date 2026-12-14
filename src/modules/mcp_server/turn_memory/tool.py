from typing import Annotated

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from modules.mcp_server.turn_memory.schema import InspectPrevTurnsResponse
from modules.mcp_server.turn_memory.service import (
    TurnMemoryService,
    get_memory_service,
)

turn_memory_mcp = FastMCP("turn-memory-tools")


@turn_memory_mcp.tool(
    version="0.1",
    title="Inspect Previous Turns",
    name="inspect_prev_turns",
    description=(
        "Retrieve full details for specific past turn IDs from the active conversation "
        "thread when turn summaries are not sufficient."
    ),
    output_schema=InspectPrevTurnsResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def inspect_prev_turns_tool(
    turn_ids: Annotated[
        list[str],
        Field(description="Up to 3 turn IDs to inspect from the active thread."),
    ],
    thread_id: Annotated[
        str | None,
        Field(
            description=(
                "Optional thread ID; omitted during active chat turns because the "
                "server enforces the current thread automatically."
            )
        ),
    ] = None,
    service: TurnMemoryService = Depends(get_memory_service),
) -> InspectPrevTurnsResponse:
    return await service.inspect_prev_turns(
        turn_ids=turn_ids,
        thread_id=thread_id,
    )
