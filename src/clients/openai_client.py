from typing import Any
from urllib.parse import urlparse

from loguru import logger
from openai import AsyncOpenAI, BadRequestError, LengthFinishReasonError
from pydantic import BaseModel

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


def optional_reasoning_kwargs(reasoning_effort: str | None = None) -> dict[str, Any]:
    """Return ``{"reasoning_effort": ...}`` only when explicitly configured, else ``{}``.

    Omitting the parameter when unset keeps calls 100% compatible with non-reasoning
    models and strict OpenAI-compatible servers (Ollama, llama.cpp, vLLM).
    """
    effort = reasoning_effort if reasoning_effort is not None else settings.LLM_REASONING_EFFORT
    if not effort:
        return {}
    cleaned = str(effort).strip().lower()
    return {"reasoning_effort": cleaned} if cleaned else {}


def _expanded_token_ceiling(current_max_tokens: int) -> int:
    cap = max(1024, int(settings.LLM_STRUCTURED_MAX_TOKENS_CAP))
    return min(max(current_max_tokens * 3, 2048), cap)


async def parse_structured_completion(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    response_format: type[BaseModel],
    fallback_system_instruction: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: float = 30.0,
    reasoning_effort: str | None = None,
) -> tuple[BaseModel | None, str]:
    """Model-agnostic structured output call with automatic ``LengthFinishReasonError`` recovery.

    Works identically across non-reasoning models (which stop at EOS immediately) and
    reasoning/thinking models (which consume thinking tokens inside ``max_tokens``):
    1. Calls ``client.chat.completions.parse(..., response_format=response_format)``.
    2. If ``LengthFinishReasonError`` occurs (thinking budget exhausted before JSON finished),
       automatically retries once with an expanded ``max_tokens`` ceiling.
    3. If ``BadRequestError`` occurs (provider rejects ``reasoning_effort`` or strict
       ``json_schema``), retries cleanly via ``json_object`` fallback (also expanding tokens
       once if ``finish_reason == "length"`` with empty/truncated content).
    """
    extra_kwargs = optional_reasoning_kwargs(reasoning_effort)

    async def _attempt_parse(token_limit: int, kwargs: dict[str, Any]) -> tuple[BaseModel | None, str]:
        comp = await client.chat.completions.parse(
            model=model,
            temperature=temperature,
            max_tokens=token_limit,
            timeout=timeout,
            messages=messages,  # type: ignore[arg-type]
            response_format=response_format,
            **kwargs,
        )
        msg = comp.choices[0].message if comp.choices else None
        if msg is None:
            return None, ""
        return getattr(msg, "parsed", None), (getattr(msg, "content", None) or "")

    async def _attempt_json_fallback(token_limit: int) -> tuple[BaseModel | None, str]:
        fallback_messages = [
            {"role": "system", "content": fallback_system_instruction},
            *messages[1:],
        ]
        comp = await client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=token_limit,
            timeout=timeout,
            messages=fallback_messages,  # type: ignore[arg-type]
            response_format={"type": "json_object"},
        )
        choice = comp.choices[0] if comp.choices else None
        content = (choice.message.content or "") if choice and choice.message else ""
        finish_reason = getattr(choice, "finish_reason", None) if choice else None
        if finish_reason == "length" and token_limit < _expanded_token_ceiling(token_limit):
            expanded = _expanded_token_ceiling(token_limit)
            logger.info(
                "Structured json_object output hit finish_reason='length' at max_tokens=%d; "
                "retrying once with max_tokens=%d.",
                token_limit,
                expanded,
            )
            comp2 = await client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=expanded,
                timeout=timeout,
                messages=fallback_messages,  # type: ignore[arg-type]
                response_format={"type": "json_object"},
            )
            content = (
                (comp2.choices[0].message.content or "")
                if comp2.choices and comp2.choices[0].message
                else ""
            )
        return None, content

    try:
        return await _attempt_parse(max_tokens, extra_kwargs)
    except LengthFinishReasonError:
        expanded = _expanded_token_ceiling(max_tokens)
        if expanded <= max_tokens:
            raise
        logger.info(
            "Model '%s' hit LengthFinishReasonError at max_tokens=%d; "
            "retrying structured parse with max_tokens=%d.",
            model,
            max_tokens,
            expanded,
        )
        return await _attempt_parse(expanded, extra_kwargs)
    except BadRequestError as exc:
        if extra_kwargs:
            logger.info(
                "Provider rejected reasoning_effort (%s); retrying structured parse without it.",
                exc,
            )
            try:
                return await _attempt_parse(max_tokens, {})
            except LengthFinishReasonError:
                expanded = _expanded_token_ceiling(max_tokens)
                if expanded <= max_tokens:
                    raise
                return await _attempt_parse(expanded, {})
            except BadRequestError:
                pass
        logger.info(
            "Provider rejected strict json_schema (%s); falling back to json_object.",
            exc,
        )
        return await _attempt_json_fallback(max_tokens)
