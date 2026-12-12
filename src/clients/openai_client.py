from urllib.parse import urlparse

from openai import AsyncOpenAI

from core.settings import settings

LOCAL_NO_AUTH_API_KEY = "local-no-auth"

_KNOWN_CLOUD_OPENAI_HOSTS: frozenset[str] = frozenset(
    {
        "openrouter.ai",
        "api.openai.com",
        "api.anthropic.com",
        "api.groq.com",
        "api.together.xyz",
        "api.fireworks.ai",
        "api.mistral.ai",
        "api.deepseek.com",
        "api.cohere.com",
        "api.cohere.ai",
        "api.perplexity.ai",
        "generativelanguage.googleapis.com",
    }
)
_KNOWN_CLOUD_HOST_SUFFIXES: tuple[str, ...] = (".openai.azure.com",)


def is_known_cloud_endpoint(base_url: str) -> bool:
    """Return True if ``base_url`` targets a known cloud API that requires an API key."""
    host = (urlparse(base_url).hostname or "").lower()
    if not host:
        return False
    return host in _KNOWN_CLOUD_OPENAI_HOSTS or host.endswith(_KNOWN_CLOUD_HOST_SUFFIXES)


def resolve_openai_api_key(
    base_url: str,
    api_key: str | None,
    *,
    auth_required: bool | None = None,
    env_var_name: str = "LLM_API_KEY",
) -> str:
    """Resolve an API key for ``AsyncOpenAI``.

    - Returns the trimmed API key when configured.
    - When unset, raises ``ValueError`` if auth is required (explicitly via
      ``auth_required=True`` or auto-detected for known cloud hosts).
    - Otherwise returns ``LOCAL_NO_AUTH_API_KEY`` to satisfy the OpenAI SDK's
      non-empty constructor requirement for unauthenticated local/VPC servers.
    """
    cleaned = (api_key or "").strip()
    if cleaned:
        return cleaned

    require_auth = (
        auth_required if auth_required is not None else is_known_cloud_endpoint(base_url)
    )
    if require_auth:
        raise ValueError(
            f"{env_var_name} is required for endpoint '{base_url}'. "
            f"Set {env_var_name} or configure a local/unauthenticated provider URL."
        )
    return LOCAL_NO_AUTH_API_KEY


def _has_distinct_vlm_config() -> bool:
    """Return True when VLM is configured with a separate URL, API key, or auth mode."""
    custom_url = (settings.VLM_PROVIDER_URL or "").strip()
    if custom_url and custom_url.rstrip("/") != settings.LLM_PROVIDER_URL.rstrip("/"):
        return True
    vlm_key = settings.get_secret(settings.VLM_API_KEY)
    if vlm_key is not None and vlm_key != settings.get_secret(settings.LLM_API_KEY):
        return True
    if (
        settings.VLM_AUTH_REQUIRED is not None
        and settings.VLM_AUTH_REQUIRED != settings.LLM_AUTH_REQUIRED
    ):
        return True
    return False


def create_llm_client() -> AsyncOpenAI:
    """Construct a fresh AsyncOpenAI client from current LLM settings."""
    base_url = settings.LLM_PROVIDER_URL
    api_key = resolve_openai_api_key(
        base_url=base_url,
        api_key=settings.get_secret(settings.LLM_API_KEY),
        auth_required=settings.LLM_AUTH_REQUIRED,
        env_var_name="LLM_API_KEY",
    )
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


def create_vlm_client() -> AsyncOpenAI:
    """Construct a fresh AsyncOpenAI client from current VLM (or fallback LLM) settings."""
    base_url = settings.resolved_vlm_provider_url
    distinct = _has_distinct_vlm_config()
    api_key = resolve_openai_api_key(
        base_url=base_url,
        api_key=settings.resolved_vlm_api_key,
        auth_required=settings.resolved_vlm_auth_required,
        env_var_name="VLM_API_KEY" if distinct else "LLM_API_KEY",
    )
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


model_client: AsyncOpenAI | None = None
vlm_client: AsyncOpenAI | None = None


async def init_model_clients() -> None:
    """Initialize and validate the shared LLM and VLM AsyncOpenAI singletons."""
    global model_client, vlm_client

    await close_model_connection()

    llm = create_llm_client()
    if _has_distinct_vlm_config():
        try:
            vlm = create_vlm_client()
        except Exception:
            await llm.close()
            raise
    else:
        vlm = llm

    model_client = llm
    vlm_client = vlm


def get_llm_client() -> AsyncOpenAI:
    """Return the shared LLM AsyncOpenAI client, initializing lazily if needed."""
    global model_client
    if model_client is None:
        model_client = create_llm_client()
    return model_client


def get_vlm_client() -> AsyncOpenAI:
    """Return the shared VLM AsyncOpenAI client (or LLM client when sharing config)."""
    global vlm_client
    if vlm_client is not None:
        return vlm_client
    if _has_distinct_vlm_config():
        vlm_client = create_vlm_client()
        return vlm_client
    return get_llm_client()


async def close_model_connection() -> None:
    """Close shared LLM and VLM clients and clear their singletons."""
    global model_client, vlm_client
    llm = model_client
    vlm = vlm_client
    model_client = None
    vlm_client = None

    first_err: Exception | None = None
    if vlm is not None and vlm is not llm:
        try:
            await vlm.close()
        except Exception as exc:
            first_err = exc
    if llm is not None:
        try:
            await llm.close()
        except Exception as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err
