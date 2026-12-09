from contextvars import ContextVar, Token
from types import TracebackType

from modules.mcp_server.schema import ToolRequestScope

_request_scope_var: ContextVar[ToolRequestScope | None] = ContextVar(
    "mcp_tool_request_scope",
    default=None,
)


def get_request_scope() -> ToolRequestScope | None:
    """Return the active ToolRequestScope, or None when invoked outside a router call."""
    return _request_scope_var.get()


class tool_request_scope:
    """Sync and async context manager binding a ToolRequestScope for one route execution."""

    def __init__(self, scope: ToolRequestScope) -> None:
        self._scope = scope
        self._token: Token[ToolRequestScope | None] | None = None

    def __enter__(self) -> ToolRequestScope:
        self._token = _request_scope_var.set(self._scope)
        return self._scope

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._token is not None:
            _request_scope_var.reset(self._token)
            self._token = None

    async def __aenter__(self) -> ToolRequestScope:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc, tb)
