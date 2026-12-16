from collections.abc import Sequence
import hashlib
from typing import Any
from uuid import UUID

from loguru import logger
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import NoInspectionAvailable

from modules.mcp_server.model import MCPServer, MCPTool
from modules.mcp_server.tool_retrieval.schema import (
    ToolCatalogItem,
    ToolIndexSyncResult,
    normalize_id_str,
)
from modules.mcp_server.tool_retrieval.vector_store import ToolCatalogVectorStore


def extract_input_param_names(input_schema: dict[str, Any] | None) -> list[str]:
    """Return sorted top-level parameter names from a JSON Schema (no field descriptions)."""
    if not isinstance(input_schema, dict):
        return []
    props = input_schema.get("properties")
    if not isinstance(props, dict):
        return []
    return [str(key).strip() for key in props.keys() if str(key).strip()]


def build_tool_retrieval_card(item: ToolCatalogItem) -> str:
    """Build the single Option-2 retrieval index card for one MCP tool.

    Intentionally excludes per-field descriptions so generic parameter boilerplate
    (`top_k`, `limit`, `thread_id`) never pollutes embeddings or the `max_k = 3` ceiling.
    """
    title_part = f" ({item.display_name.strip()})" if item.display_name else ""
    server_label = (item.server_name or item.server_slug or "").strip()
    header = f"Tool: {item.tool_name.strip()}{title_part}"
    if server_label:
        header = f"{header} | Server: {server_label}"

    desc = (item.description or "").strip() or item.tool_name.strip()
    param_names = extract_input_param_names(item.input_schema)
    inputs_line = f"Inputs: {', '.join(param_names)}" if param_names else "Inputs: none"
    return f"{header}\nDescription: {desc}\n{inputs_line}"


def compute_retrieval_hash(card_text: str) -> str:
    """Compute deterministic SHA-256 hex hash of a tool's retrieval card."""
    return hashlib.sha256(card_text.encode("utf-8")).hexdigest()


def orm_tool_to_catalog_item(
    tool: MCPTool,
    *,
    server: MCPServer | None = None,
) -> ToolCatalogItem:
    """Convert a persisted `MCPTool` ORM instance into a `ToolCatalogItem`."""
    if server is not None:
        srv: Any = server
    else:
        try:
            state = sa_inspect(tool)
            srv = None if "server" in state.unloaded else getattr(tool, "server", None)
        except NoInspectionAvailable:
            srv = getattr(tool, "server", None)
    return ToolCatalogItem(
        tool_id=str(tool.id),
        server_id=normalize_id_str(tool.server_id),
        server_slug=str(getattr(srv, "slug", "") or ""),
        server_name=str(getattr(srv, "name", "") or ""),
        tool_name=str(tool.tool_name),
        display_name=tool.display_name,
        description=str(tool.description or tool.tool_name),
        input_schema=dict(tool.input_schema or {"type": "object", "properties": {}}),
        risk_level=tool.risk_level,
        effective_approval_mode=tool.default_approval_mode,
        is_enabled_globally=bool(tool.is_enabled_globally),
    )


class ToolCatalogIndexer:
    """Idempotent Qdrant catalog indexer synced from `MCPRegistryService` lifecycle hooks."""

    def __init__(
        self,
        *,
        vector_store: ToolCatalogVectorStore | None = None,
    ) -> None:
        self.vector_store = vector_store or ToolCatalogVectorStore()

    async def upsert_tools(
        self,
        tools: Sequence[ToolCatalogItem],
        *,
        removed_tool_ids: Sequence[UUID | str] = (),
    ) -> ToolIndexSyncResult:
        """Diff tools via `content_hash` + governance flags, upsert changed tools, and prune removed IDs."""
        if not self.vector_store.is_available():
            logger.info(
                "Skipping MCP tool catalog Qdrant sync (Qdrant disabled or uninitialized)."
            )
            return ToolIndexSyncResult(skipped_disabled=True)

        items = list(tools)
        removed_ids = [str(tid) for tid in removed_tool_ids if str(tid).strip()]
        if not items and not removed_ids:
            return ToolIndexSyncResult()

        try:
            existing = await self.vector_store.get_existing_payloads(
                [item.tool_id for item in items]
            )
            to_upsert: list[tuple[str, str, dict[str, Any]]] = []
            skipped_unchanged = 0

            for item in items:
                card = build_tool_retrieval_card(item)
                content_hash = compute_retrieval_hash(card)
                prev = existing.get(item.tool_id)
                if (
                    prev is not None
                    and prev.get("content_hash") == content_hash
                    and prev.get("risk_level") == item.risk_level.value
                    and bool(prev.get("is_enabled_globally"))
                    == bool(item.is_enabled_globally)
                ):
                    skipped_unchanged += 1
                    continue

                payload = {
                    "tool_id": item.tool_id,
                    "server_id": item.server_id,
                    "server_slug": item.server_slug,
                    "tool_name": item.tool_name,
                    "risk_level": item.risk_level.value,
                    "is_enabled_globally": bool(item.is_enabled_globally),
                    "content_hash": content_hash,
                    "retrieval_text": card,
                }
                to_upsert.append((item.tool_id, card, payload))

            upserted = (
                await self.vector_store.upsert_tool_points(to_upsert)
                if to_upsert
                else 0
            )
            deleted = (
                await self.vector_store.delete_by_tool_ids(removed_ids)
                if removed_ids
                else 0
            )
            return ToolIndexSyncResult(
                upserted=upserted,
                skipped_unchanged=skipped_unchanged,
                deleted=deleted,
            )
        except Exception as exc:
            logger.warning(
                "Best-effort MCP tool catalog Qdrant sync failed ({}: {}); Postgres state preserved.",
                type(exc).__name__,
                exc,
            )
            return ToolIndexSyncResult()

    async def delete_tools(self, tool_ids: Sequence[UUID | str]) -> int:
        """Best-effort deletion of tool points by `tool_id`."""
        if not self.vector_store.is_available():
            return 0
        try:
            return await self.vector_store.delete_by_tool_ids(
                [str(tid) for tid in tool_ids]
            )
        except Exception as exc:
            logger.warning(
                "Best-effort MCP tool deletion from Qdrant failed ({}: {}).",
                type(exc).__name__,
                exc,
            )
            return 0

    async def delete_server_tools(self, server_id: UUID | str) -> bool:
        """Best-effort deletion of all tool points owned by `server_id`."""
        if not self.vector_store.is_available():
            return False
        try:
            await self.vector_store.delete_by_server_id(server_id)
            return True
        except Exception as exc:
            logger.warning(
                "Best-effort MCP server tool deletion from Qdrant failed for server={} ({}: {}).",
                server_id,
                type(exc).__name__,
                exc,
            )
            return False


__all__ = [
    "extract_input_param_names",
    "build_tool_retrieval_card",
    "compute_retrieval_hash",
    "orm_tool_to_catalog_item",
    "ToolCatalogIndexer",
]
