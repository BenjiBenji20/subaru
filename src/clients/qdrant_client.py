from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient

from core.settings import settings

_qdrant_client: AsyncQdrantClient | None = None


async def init_qdrant_client() -> None:
    """Initialize the singleton AsyncQdrantClient (remote HTTP/gRPC or local embedded path)."""
    global _qdrant_client

    if _qdrant_client is not None:
        await close_qdrant_connection()

    endpoint = (settings.QDRANT_CLUSTER_ENDPOINT or "").strip() or None
    local_path = (settings.QDRANT_LOCAL_PATH or "").strip() or None

    if endpoint is None and local_path is not None:
        if local_path != ":memory:":
            Path(local_path).mkdir(parents=True, exist_ok=True)
        _qdrant_client = AsyncQdrantClient(path=local_path)
        return

    client_kwargs: dict[str, Any] = {
        "url": endpoint,
        "api_key": settings.get_secret(settings.QDRANT_API_KEY),
    }
    if settings.QDRANT_PREFER_GRPC:
        client_kwargs["prefer_grpc"] = True

    _qdrant_client = AsyncQdrantClient(**client_kwargs)


async def close_qdrant_connection() -> None:
    """Close the singleton AsyncQdrantClient and clear the reference."""
    global _qdrant_client
    client = _qdrant_client
    _qdrant_client = None
    if client is not None:
        await client.close()


def qdrant_client() -> AsyncQdrantClient | None:
    """Return the active singleton AsyncQdrantClient."""
    return _qdrant_client
