from openai import AsyncOpenAI

from clients.openai_client import resolve_openai_api_key
from core.settings import settings

embedder_model: AsyncOpenAI | None = None


def create_embedder_client() -> AsyncOpenAI:
    """Construct a fresh AsyncOpenAI client from current embedding provider settings."""
    base_url = settings.EMBEDDING_MODEL_PROVIDER_URL
    api_key = resolve_openai_api_key(
        base_url=base_url,
        api_key=settings.get_secret(settings.EMBEDDING_MODEL_API_KEY),
        auth_required=settings.EMBEDDING_AUTH_REQUIRED,
        env_var_name="EMBEDDING_MODEL_API_KEY",
    )
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


async def init_embedder_client() -> None:
    """Initialize and validate the shared embedding AsyncOpenAI singleton."""
    global embedder_model
    await close_embedder_connection()
    embedder_model = create_embedder_client()


def get_embedder_client() -> AsyncOpenAI:
    """Return the shared embedding AsyncOpenAI client, initializing lazily if needed."""
    global embedder_model
    if embedder_model is None:
        embedder_model = create_embedder_client()
    return embedder_model


async def close_embedder_connection() -> None:
    """Close the shared embedding AsyncOpenAI client and clear its singleton."""
    global embedder_model
    client = embedder_model
    embedder_model = None
    if client is not None:
        await client.close()
