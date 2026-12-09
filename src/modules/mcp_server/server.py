from fastmcp import FastMCP

from core.settings import settings
from modules.mcp_server.router.single_step.tools import single_step_mcp


def create_mcp_server(name: str | None = None) -> FastMCP:
    """Create a FastMCP server instance."""
    return FastMCP(name=name or f"{settings.APP_NAME}-mcp")


rag_mcp: FastMCP = create_mcp_server()
rag_mcp.mount(single_step_mcp)

mcp_http_app = rag_mcp.http_app(path="/")
