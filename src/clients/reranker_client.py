from typing import Any

import httpx
from litellm import RerankResponse, arerank

from core.settings import settings

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_TRANSPORT_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    ConnectionError,
    TimeoutError,
)


class RerankerTransientError(Exception):
    """Provider-agnostic retryable reranker failure (timeout, network error, 429, or 5xx)."""


def _is_transient_reranker_error(exc: BaseException) -> bool:
    if isinstance(exc, _RETRYABLE_TRANSPORT_ERRORS):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code in _RETRYABLE_STATUS_CODES:
        return True
    return "timed out" in str(exc).lower()


async def reranker_client(
    query: str,
    documents: list[str],
    top_k: int = 5,
    timeout: float = 30.0,
) -> RerankResponse:
    try:
        api_key = settings.get_secret(settings.RERANKER_MODEL_API_KEY)
        kwargs: dict[str, Any] = {
            "model": settings.RERANKER_MODEL_MODEL_NAME,
            "custom_llm_provider": settings.RERANKER_PROVIDER,
            "api_base": settings.RERANKER_MODEL_PROVIDER_URL,
            "query": query,
            "documents": documents,
            "top_n": top_k,
            "return_documents": False,
            "timeout": timeout,
        }
        if api_key is not None:
            kwargs["api_key"] = api_key
        return await arerank(**kwargs)
    except Exception as exc:
        if _is_transient_reranker_error(exc):
            raise RerankerTransientError(str(exc)) from exc
        raise
