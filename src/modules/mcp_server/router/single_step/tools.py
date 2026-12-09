from typing import Annotated

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from modules.mcp_server.router.single_step.schema import (
    DuckDBQueryResponse,
    ExpandContextResponse,
    InspectImageResponse,
    InspectPrevTurnsResponse,
    SearchChunksResponse,
)
from modules.mcp_server.router.single_step.service import (
    SingleStepService,
    get_duckdb_service,
    get_expand_context_service,
    get_memory_service,
    get_search_chunks_service,
    get_vision_service,
)

single_step_mcp = FastMCP("single-step-tools")


@single_step_mcp.tool(
    version="0.1",
    title="Run Read-Only DuckDB SQL",
    name="run_duckdb_sql",
    description=(
        "Execute a read-only SELECT or WITH SQL query against ingested Excel/CSV "
        "DuckDB tables for exact aggregations, filtering, joins, and calculations."
    ),
    output_schema=DuckDBQueryResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def run_duckdb_sql_tool(
    sql: Annotated[
        str,
        Field(
            description=(
                "Read-only DuckDB SELECT or WITH query using exact ingested table "
                "and column names."
            )
        ),
    ],
    service: SingleStepService = Depends(get_duckdb_service),
) -> DuckDBQueryResponse:
    return await service.run_duckdb_sql(sql)


@single_step_mcp.tool(
    version="0.1",
    title="Expand Chunk Context",
    name="expand_chunk_context",
    description=(
        "Fetch immediately adjacent (previous/next) or parent document chunks "
        "around a chunk_id when a passage cuts off mid-section or needs surrounding context."
    ),
    output_schema=ExpandContextResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def expand_chunk_context_tool(
    chunk_id: Annotated[
        str,
        Field(description="UUID of the chunk to expand surrounding context around."),
    ],
    include_prev: Annotated[
        bool,
        Field(description="Include the immediately preceding sibling chunk."),
    ] = True,
    include_next: Annotated[
        bool,
        Field(description="Include the immediately following sibling chunk."),
    ] = True,
    include_parent: Annotated[
        bool,
        Field(description="Include the parent section chunk if linked."),
    ] = False,
    service: SingleStepService = Depends(get_expand_context_service),
) -> ExpandContextResponse:
    return await service.expand_chunk_context(
        chunk_id=chunk_id,
        include_prev=include_prev,
        include_next=include_next,
        include_parent=include_parent,
    )


@single_step_mcp.tool(
    version="0.1",
    title="Search Document Chunks",
    name="search_document_chunks",
    description=(
        "Run a targeted hybrid search with a sharper or rephrased query to retrieve "
        "additional relevant document chunks not already in context."
    ),
    output_schema=SearchChunksResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def search_document_chunks_tool(
    rewritten_query: Annotated[
        str,
        Field(description="Focused or rephrased search query targeting missing details."),
    ],
    chunk_types: Annotated[
        list[str] | None,
        Field(description="Optional filter among: text, table, image, code."),
    ] = None,
    top_k: Annotated[
        int,
        Field(description="Maximum number of new chunks to return (capped at 6)."),
    ] = 5,
    service: SingleStepService = Depends(get_search_chunks_service),
) -> SearchChunksResponse:
    return await service.search_document_chunks(
        rewritten_query=rewritten_query,
        chunk_types=chunk_types,
        top_k=top_k,
    )


@single_step_mcp.tool(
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
    service: SingleStepService = Depends(get_memory_service),
) -> InspectPrevTurnsResponse:
    return await service.inspect_prev_turns(
        turn_ids=turn_ids,
        thread_id=thread_id,
    )


@single_step_mcp.tool(
    version="0.1",
    title="Inspect Image Asset",
    name="inspect_image",
    description=(
        "Re-inspect an ingested S3 figure, chart, or diagram with a vision model "
        "when the text caption is insufficient or needs closer visual verification."
    ),
    output_schema=InspectImageResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def inspect_image_tool(
    asset_key: Annotated[
        str,
        Field(description="S3 asset URI (s3://bucket/object_key) from a retrieved image chunk."),
    ],
    question: Annotated[
        str,
        Field(description="Specific visual question to verify or extract from the image."),
    ],
    service: SingleStepService = Depends(get_vision_service),
) -> InspectImageResponse:
    return await service.inspect_image(
        asset_key=asset_key,
        question=question,
    )
