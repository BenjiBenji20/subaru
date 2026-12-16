from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from database.db_session import get_async_db
from modules.mcp_server.model import (
    MCPApprovalMode,
    MCPAuthType,
    MCPConnectionStatus,
    MCPServer,
    MCPServerType,
    MCPTool,
    MCPToolRisk,
    MCPTransport,
    UserMCPConnection,
    UserToolPolicy,
)
from modules.system.rbac.rbac_model import Permission


class MCPRegistryRepository:
    """Async SQLAlchemy 2.0 flush-only repository for MCP governance & user connections."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Permission Validation
    # ------------------------------------------------------------------

    async def get_permission_by_id(self, permission_id: UUID) -> Permission | None:
        stmt = select(Permission).where(Permission.id == permission_id).limit(1)
        return (await self.db.execute(stmt)).scalars().first()

    # ------------------------------------------------------------------
    # MCP Servers & Tools (Admin Catalog)
    # ------------------------------------------------------------------

    async def get_server_by_id(
        self,
        server_id: UUID,
        *,
        include_tools: bool = False,
    ) -> MCPServer | None:
        stmt = (
            select(MCPServer)
            .options(selectinload(MCPServer.required_permission))
            .where(MCPServer.id == server_id)
        )
        if include_tools:
            stmt = stmt.options(
                selectinload(MCPServer.tools).selectinload(MCPTool.required_permission)
            )
        return (await self.db.execute(stmt)).scalars().first()

    async def get_server_by_slug(
        self,
        slug: str,
        *,
        include_tools: bool = False,
    ) -> MCPServer | None:
        stmt = (
            select(MCPServer)
            .options(selectinload(MCPServer.required_permission))
            .where(MCPServer.slug == slug)
            .limit(1)
        )
        if include_tools:
            stmt = stmt.options(
                selectinload(MCPServer.tools).selectinload(MCPTool.required_permission)
            )
        return (await self.db.execute(stmt)).scalars().first()

    async def list_servers(
        self,
        *,
        active_only: bool = False,
        include_tools: bool = False,
    ) -> list[MCPServer]:
        stmt = select(MCPServer).options(selectinload(MCPServer.required_permission))
        if include_tools:
            stmt = stmt.options(
                selectinload(MCPServer.tools).selectinload(MCPTool.required_permission)
            )
        else:
            stmt = stmt.options(selectinload(MCPServer.tools))
        if active_only:
            stmt = stmt.where(MCPServer.is_active.is_(True))
        stmt = stmt.order_by(MCPServer.created_at.asc())
        return list((await self.db.execute(stmt)).scalars().all())

    async def create_server(
        self,
        *,
        slug: str,
        name: str,
        description: str | None,
        server_type: MCPServerType,
        transport: MCPTransport,
        endpoint_url: str | None,
        auth_type: MCPAuthType,
        oauth_config_json: dict[str, Any] | None,
        required_permission_id: UUID | None,
        registered_by_user_id: UUID | None,
        is_active: bool = True,
    ) -> MCPServer:
        server = MCPServer(
            slug=slug,
            name=name,
            description=description,
            server_type=server_type,
            transport=transport,
            endpoint_url=endpoint_url,
            auth_type=auth_type,
            oauth_config_json=oauth_config_json,
            required_permission_id=required_permission_id,
            registered_by_user_id=registered_by_user_id,
            is_active=is_active,
        )
        self.db.add(server)
        await self.db.flush()
        return server

    async def update_server(
        self,
        server: MCPServer,
        updates: dict[str, Any],
    ) -> MCPServer:
        for field_name, value in updates.items():
            if hasattr(server, field_name):
                setattr(server, field_name, value)
        self.db.add(server)
        await self.db.flush()
        return server

    async def delete_server(self, server: MCPServer) -> None:
        await self.db.delete(server)
        await self.db.flush()

    async def get_tool_by_id(self, tool_id: UUID) -> MCPTool | None:
        stmt = (
            select(MCPTool)
            .options(
                selectinload(MCPTool.required_permission),
                selectinload(MCPTool.server).selectinload(
                    MCPServer.required_permission
                ),
            )
            .where(MCPTool.id == tool_id)
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def upsert_synced_tools(
        self,
        *,
        server: MCPServer,
        tool_definitions: list[dict[str, Any]],
        default_risk: MCPToolRisk = MCPToolRisk.READ_ONLY,
        default_approval: MCPApprovalMode = MCPApprovalMode.REQUIRE_HIL,
    ) -> list[MCPTool]:
        """Idempotently upsert synced tool definitions for `server` without wiping admin overrides."""
        existing_stmt = (
            select(MCPTool)
            .options(selectinload(MCPTool.required_permission))
            .where(MCPTool.server_id == server.id)
        )
        existing_rows = list((await self.db.execute(existing_stmt)).scalars().all())
        by_name = {row.tool_name: row for row in existing_rows}

        synced: list[MCPTool] = []
        for item in tool_definitions:
            tname = str(item["tool_name"]).strip()
            desc = str(item.get("description") or "").strip() or tname
            schema = item.get("input_schema") or {"type": "object", "properties": {}}
            display_name = item.get("display_name")

            if tname in by_name:
                tool = by_name[tname]
                tool.description = desc
                tool.input_schema = schema
                if display_name and not tool.display_name:
                    tool.display_name = display_name
                self.db.add(tool)
                synced.append(tool)
            else:
                tool = MCPTool(
                    server_id=server.id,
                    tool_name=tname,
                    display_name=display_name,
                    description=desc,
                    input_schema=schema,
                    risk_level=item.get("risk_level", default_risk),
                    default_approval_mode=item.get(
                        "default_approval_mode", default_approval
                    ),
                    is_enabled_globally=True,
                )
                self.db.add(tool)
                synced.append(tool)

        server.last_synced_at = datetime.now(timezone.utc)
        self.db.add(server)
        await self.db.flush()
        return synced

    async def update_tool(
        self,
        tool: MCPTool,
        updates: dict[str, Any],
    ) -> MCPTool:
        for field_name, value in updates.items():
            if hasattr(tool, field_name):
                setattr(tool, field_name, value)
        self.db.add(tool)
        await self.db.flush()
        return tool

    # ------------------------------------------------------------------
    # User MCP Connections & Per-Tool Policies
    # ------------------------------------------------------------------

    async def get_user_connection_by_id(
        self,
        *,
        user_id: UUID,
        connection_id: UUID,
    ) -> UserMCPConnection | None:
        stmt = (
            select(UserMCPConnection)
            .options(
                selectinload(UserMCPConnection.server).selectinload(
                    MCPServer.required_permission
                ),
                selectinload(UserMCPConnection.tool_policies).selectinload(
                    UserToolPolicy.tool
                ),
            )
            .where(
                UserMCPConnection.id == connection_id,
                UserMCPConnection.user_id == user_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def get_user_connection_by_server(
        self,
        *,
        user_id: UUID,
        server_id: UUID,
    ) -> UserMCPConnection | None:
        stmt = (
            select(UserMCPConnection)
            .where(
                UserMCPConnection.user_id == user_id,
                UserMCPConnection.server_id == server_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def list_user_connections(
        self,
        *,
        user_id: UUID,
    ) -> list[UserMCPConnection]:
        stmt = (
            select(UserMCPConnection)
            .options(
                selectinload(UserMCPConnection.server).selectinload(
                    MCPServer.required_permission
                ),
                selectinload(UserMCPConnection.tool_policies).selectinload(
                    UserToolPolicy.tool
                ),
            )
            .where(UserMCPConnection.user_id == user_id)
            .order_by(UserMCPConnection.created_at.desc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def create_user_connection(
        self,
        *,
        user_id: UUID,
        server_id: UUID,
        encrypted_credentials: bytes | None,
        key_version: str | None,
        token_expires_at: datetime | None,
        external_account_label: str | None,
    ) -> UserMCPConnection:
        conn = UserMCPConnection(
            user_id=user_id,
            server_id=server_id,
            status=MCPConnectionStatus.CONNECTED,
            is_enabled=True,
            encrypted_credentials=encrypted_credentials,
            key_version=key_version,
            token_expires_at=token_expires_at,
            external_account_label=external_account_label,
        )
        self.db.add(conn)
        await self.db.flush()
        return conn

    async def update_user_connection(
        self,
        conn: UserMCPConnection,
        updates: dict[str, Any],
    ) -> UserMCPConnection:
        for field_name, value in updates.items():
            if hasattr(conn, field_name):
                setattr(conn, field_name, value)
        self.db.add(conn)
        await self.db.flush()
        return conn

    async def delete_user_connection(self, conn: UserMCPConnection) -> None:
        await self.db.delete(conn)
        await self.db.flush()

    async def get_user_tool_policy(
        self,
        *,
        user_id: UUID,
        tool_id: UUID,
    ) -> UserToolPolicy | None:
        stmt = (
            select(UserToolPolicy)
            .options(selectinload(UserToolPolicy.tool))
            .where(
                UserToolPolicy.user_id == user_id,
                UserToolPolicy.tool_id == tool_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def upsert_user_tool_policy(
        self,
        *,
        user_id: UUID,
        connection_id: UUID,
        tool_id: UUID,
        is_enabled: bool,
        approval_mode: MCPApprovalMode,
    ) -> UserToolPolicy:
        existing = await self.get_user_tool_policy(user_id=user_id, tool_id=tool_id)
        if existing is not None:
            existing.connection_id = connection_id
            existing.is_enabled = is_enabled
            existing.approval_mode = approval_mode
            self.db.add(existing)
            await self.db.flush()
            return existing

        policy = UserToolPolicy(
            user_id=user_id,
            connection_id=connection_id,
            tool_id=tool_id,
            is_enabled=is_enabled,
            approval_mode=approval_mode,
        )
        self.db.add(policy)
        await self.db.flush()
        return policy
