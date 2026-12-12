from qdrant_client import AsyncQdrantClient
from core.settings import settings

_qdrant_client: AsyncQdrantClient = None

async def init_qdrant_client():
    global _qdrant_client
    _qdrant_client = AsyncQdrantClient(
        url=(settings.QDRANT_CLUSTER_ENDPOINT or "").strip() or None,
        api_key=settings.get_secret(settings.QDRANT_API_KEY),
    )

async def close_qdrant_connection():
    global _qdrant_client
    client = _qdrant_client
    _qdrant_client = None
    if client:
        await client.close()

def qdrant_client() -> AsyncQdrantClient:
    return _qdrant_client
