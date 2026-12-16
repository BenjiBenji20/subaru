from collections.abc import Sequence
from uuid import UUID

from modules.mcp_server.tool_retrieval.indexer import ToolCatalogIndexer
from modules.mcp_server.tool_retrieval.retriever import AdaptiveToolRetriever
from modules.mcp_server.tool_retrieval.schema import (
    ToolCatalogItem,
    ToolIndexSyncResult,
    ToolSelectionResult,
)
from modules.mcp_server.tool_retrieval.vector_store import ToolCatalogVectorStore


class MCPToolRetrievalService:
    """Facade combining `ToolCatalogIndexer` and `AdaptiveToolRetriever` for DI into routers."""

    def __init__(
        self,
        *,
        vector_store: ToolCatalogVectorStore | None = None,
        indexer: ToolCatalogIndexer | None = None,
        retriever: AdaptiveToolRetriever | None = None,
    ) -> None:
        self.vector_store = vector_store or ToolCatalogVectorStore()
        self.indexer = indexer or ToolCatalogIndexer(vector_store=self.vector_store)
        self.retriever = retriever or AdaptiveToolRetriever(
            vector_store=self.vector_store
        )

    async def upsert_tools(
        self,
        tools: Sequence[ToolCatalogItem],
        *,
        removed_tool_ids: Sequence[UUID | str] = (),
    ) -> ToolIndexSyncResult:
        return await self.indexer.upsert_tools(
            tools,
            removed_tool_ids=removed_tool_ids,
        )

    async def delete_server_tools(self, server_id: UUID | str) -> bool:
        return await self.indexer.delete_server_tools(server_id)

    async def select_tools(
        self,
        *,
        thought_query: str,
        authorized_tools: Sequence[ToolCatalogItem],
        max_k: int | None = None,
    ) -> ToolSelectionResult:
        return await self.retriever.select_tools(
            thought_query=thought_query,
            authorized_tools=authorized_tools,
            max_k=max_k,
        )

    async def select_tools_for_thoughts(
        self,
        *,
        thoughts: Sequence[str],
        authorized_tools: Sequence[ToolCatalogItem],
        max_per_thought: int | None = None,
        max_total: int | None = None,
    ) -> ToolSelectionResult:
        return await self.retriever.select_tools_for_thoughts(
            thoughts=thoughts,
            authorized_tools=authorized_tools,
            max_per_thought=max_per_thought,
            max_total=max_total,
        )


def get_mcp_tool_retrieval_service() -> MCPToolRetrievalService:
    """FastAPI DI provider for `MCPToolRetrievalService`."""
    return MCPToolRetrievalService()


__all__ = [
    "MCPToolRetrievalService",
    "get_mcp_tool_retrieval_service",
]
