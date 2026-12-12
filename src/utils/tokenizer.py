import logging
import os
import re
from typing import Any

import tiktoken

from core.settings import settings

logger = logging.getLogger(__name__)

_FALLBACK_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_tokenizer_cache: dict[tuple[str, str | None], Any] = {}


class FallbackTokenizer:
    """Offline word/subword estimator used when tiktoken cache is unavailable."""

    def __init__(self, encoding_name: str):
        self.name = f"fallback:{encoding_name}"
        self.encoding_name = encoding_name

    def encode(self, text: str, disallowed_special: Any = ()) -> list[int]:
        if not text:
            return []
        tokens: list[int] = []
        for piece in _FALLBACK_TOKEN_RE.findall(text):
            if len(piece) <= 6:
                tokens.append(1)
            else:
                tokens.extend([1] * max(1, (len(piece) + 3) // 4))
        return tokens

    def decode(self, tokens: list[int]) -> str:
        return " ".join(str(t) for t in tokens)


def clear_tokenizer_cache() -> None:
    """Clear cached tokenizer instances (useful for tests and config reloads)."""
    _tokenizer_cache.clear()


def get_tokenizer(
    encoding_name: str | None = None,
) -> tiktoken.Encoding | FallbackTokenizer:
    """Lazily load and cache the configured tiktoken encoding with offline fallback."""
    resolved_encoding = (
        encoding_name or settings.TOKENIZER_ENCODING or "cl100k_base"
    ).strip()
    cache_dir = (settings.TIKTOKEN_CACHE_DIR or "").strip() or None
    cache_key = (resolved_encoding, cache_dir)

    cached = _tokenizer_cache.get(cache_key)
    if cached is not None:
        return cached

    if cache_dir is not None and not os.environ.get("TIKTOKEN_CACHE_DIR"):
        os.environ["TIKTOKEN_CACHE_DIR"] = cache_dir

    try:
        tokenizer: tiktoken.Encoding | FallbackTokenizer = tiktoken.get_encoding(
            resolved_encoding
        )
    except Exception as exc:
        logger.warning(
            "Failed to load tiktoken encoding '%s' (%s: %s). "
            "Falling back to offline token estimator.",
            resolved_encoding,
            type(exc).__name__,
            exc,
        )
        tokenizer = FallbackTokenizer(resolved_encoding)

    _tokenizer_cache[cache_key] = tokenizer
    return tokenizer


def count_tokens(text: str, encoding_name: str | None = None) -> int:
    """Count tokens using the lazily loaded tokenizer."""
    if not text:
        return 0
    return len(get_tokenizer(encoding_name).encode(text, disallowed_special=()))
