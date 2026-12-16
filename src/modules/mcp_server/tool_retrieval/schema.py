from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from modules.mcp_server.model import MCPApprovalMode, MCPToolRisk


class ToolCatalogItem(BaseModel):
    """Canonical internal representation of an authorized MCP tool for indexing and routing."""

    tool_id: str = Field(
        description="Canonical tool ID (usually str(mcp_tools.id) UUID).",
    )
    server_id: str | None = Field(
        default=None,
        description="Owning MCP server UUID string when persisted in mcp.mcp_servers.",
    )
    server_slug: str = Field(default="", description="Owning MCP server slug.")
    server_name: str = Field(default="", description="Human-readable MCP server name.")
    tool_name: str = Field(description="Exact MCP tool invocation name.")
    display_name: str | None = Field(default=None, description="Optional friendly title.")
    description: str = Field(description="Context-rich tool description.")
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}},
        description="Full JSON Schema for the tool's input arguments.",
    )
    risk_level: MCPToolRisk = Field(default=MCPToolRisk.READ_ONLY)
    effective_approval_mode: MCPApprovalMode = Field(
        default=MCPApprovalMode.AUTO_APPROVE
    )
    is_enabled_globally: bool = Field(default=True)

    @property
    def requires_approval(self) -> bool:
        return (
            self.risk_level == MCPToolRisk.DESTRUCTIVE
            or self.effective_approval_mode == MCPApprovalMode.REQUIRE_HIL
        )

    def to_planner_spec(self) -> dict[str, Any]:
        """Full tool descriptor passed to the planner once selected."""
        return {
            "tool_name": self.tool_name,
            "description": self.description,
            "input_schema": dict(self.input_schema or {}),
            "requires_approval": self.requires_approval,
        }

    def to_openai_tool_schema(self) -> dict[str, Any]:
        """OpenAI function-calling schema for single-tool argument binding."""
        return {
            "type": "function",
            "function": {
                "name": self.tool_name,
                "description": self.description,
                "parameters": dict(
                    self.input_schema or {"type": "object", "properties": {}}
                ),
            },
        }


class ToolRetrievalHit(BaseModel):
    """One candidate tool returned from Qdrant hybrid search before full hydration."""

    tool_id: str
    tool_name: str
    server_id: str | None = None
    retrieval_text: str = ""
    rrf_score: float = 0.0
    rerank_score: float | None = None


class ToolSelectionResult(BaseModel):
    """Outcome of AdaptiveToolRetriever for one or more model thoughts."""

    tools: list[ToolCatalogItem] = Field(default_factory=list)
    bypassed_retrieval: bool = False
    used_fallback: bool = False
    queries_run: list[str] = Field(default_factory=list)


class ToolIndexSyncResult(BaseModel):
    """Summary returned by ToolCatalogIndexer upsert/delete operations."""

    upserted: int = 0
    skipped_unchanged: int = 0
    deleted: int = 0
    skipped_disabled: bool = False


def normalize_id_str(value: UUID | str | None) -> str | None:
    if value is None:
        return None
    return str(value)


__all__ = [
    "ToolCatalogItem",
    "ToolRetrievalHit",
    "ToolSelectionResult",
    "ToolIndexSyncResult",
    "normalize_id_str",
]
