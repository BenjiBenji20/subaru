from pydantic import BaseModel, Field


class AgentWorkspaceDocResult(BaseModel):
    """Compact LLM-safe payload returned by MCP workspace document tools."""

    document_id: str = Field(description="UUID of the workspace document.")
    title: str = Field(description="Document title.")
    version_number: int = Field(description="Active or requested revision number.")
    status: str = Field(description="Document lifecycle status (draft, finalized, etc.).")
    deduplicated: bool = Field(
        default=False,
        description="True when update content matched the latest revision hash.",
    )
    content_markdown: str = Field(
        default="",
        description="Markdown content of the document (populated on read, truncated if oversized).",
    )
    notice: str | None = Field(
        default=None,
        description="Optional status or truncation note.",
    )


__all__ = ["AgentWorkspaceDocResult"]
